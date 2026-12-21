# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The bottom-up PerfModel roofline and the HF metadata it reads."""

from __future__ import annotations

import json
from pathlib import Path

import dataclasses

import pytest

from hyperloom_common.gpu_card import GpuCard
from hyperloom.roofline import roofline_ceiling as rc
from hyperloom.roofline import roofline_model_meta as rmm
from hyperloom.roofline.tests import _decode_step as step
from hyperloom.tests.session_fixtures import MI325X_CARD, MI355X_CARD

R9700_CARD = GpuCard("AMD Radeon AI PRO R9700", "7551", "gfx1201", 64, 32624, 640.0, 2920)


# ---- op formulas ----


def test_gemm_flops_is_two_mnk():
    assert rc._gemm_flops(M=4, N=8, K=16) == 2.0 * 4 * 8 * 16


def test_sdpa_flops_counts_both_matmuls():
    b, n_q, h_q, n_kv, h_kv, d = 2, 3, 8, 5, 2, 64
    expected = b * h_q * (2.0 * n_q * n_kv * d) * 2
    assert rc._sdpa_flops(rc._SdpaShape(b, n_q, h_q, n_kv, h_kv, d, d), causal=False) == expected


def test_causal_masking_halves_prefill_attention_only():
    """Halved when the two lengths match; decode (N_Q=1) is untouched."""
    prefill = rc._SdpaShape(2, 7, 8, 7, 2, 64, 64)
    assert rc._sdpa_flops(prefill, causal=True) == rc._sdpa_flops(prefill, causal=False) / 2.0

    decode = rc._SdpaShape(2, 1, 8, 7, 2, 64, 64)
    assert rc._sdpa_flops(decode, causal=True) == rc._sdpa_flops(decode, causal=False)


def test_sdpa_bytes_reads_kv_at_the_kv_head_count():
    """GQA is the point of the split: K/V are sized by H_KV, Q and out by H_Q."""
    b, n_q, h_q, n_kv, h_kv, d, bpe = 2, 3, 8, 5, 2, 64, 2.0
    expected = (b * n_q * h_q * d + b * n_kv * h_kv * d * 2 + b * n_q * h_q * d) * bpe
    assert rc._sdpa_bytes(rc._SdpaShape(b, n_q, h_q, n_kv, h_kv, d, d), bpe) == expected


def test_fused_moe_flops_counts_gate_up_down_and_aggregation():
    m, k, n, topk = 4, 16, 32, 2
    expected = 2.0 * m * k * n * topk * 2 + 2.0 * m * k * n * topk + m * k * (2 * topk - 1)
    assert rc._fused_moe_flops(rc._MoeShape(M=m, K=k, N=n, num_experts=8, topk=topk)) == expected


def test_fused_moe_active_experts_saturate_with_batch_size():
    """Coupon collector: one token touches topk experts, a large batch touches all."""
    k, n, num_experts, topk, bpe = 16, 32, 8, 2, 2.0

    def _expert_bytes(m):
        # Subtract the activation terms to leave the expert-weight reads.
        shape = rc._MoeShape(M=m, K=k, N=n, num_experts=num_experts, topk=topk)
        return rc._fused_moe_bytes(shape, weight_bpe=bpe) - 2 * m * k * bpe

    one_token = _expert_bytes(1)
    assert one_token == pytest.approx(topk * n * k * bpe * 3)

    all_experts = num_experts * n * k * bpe * 3
    assert _expert_bytes(4096) == pytest.approx(all_experts)
    assert one_token < _expert_bytes(8) < all_experts


def test_fused_moe_bytes_defaults_activations_to_the_weight_width():
    shape = rc._MoeShape(M=4, K=16, N=32, num_experts=8, topk=2)
    assert rc._fused_moe_bytes(shape, weight_bpe=1.0) == rc._fused_moe_bytes(shape, weight_bpe=1.0, act_bpe=1.0)


# ---- perfmodel_decode_tok_per_sec ----


def _dense_meta(**over) -> rmm.ModelMeta:
    """A small dense model whose every PerfModel input is populated."""
    base = dict(
        weight_bytes=16 * 1024**3,
        num_layers=4,
        num_kv_heads=2,
        head_dim=64,
        weight_dtype_bytes=2.0,
        hidden_size=512,
        intermediate_size=1024,
        vocab_size=32000,
        num_attention_heads=8,
    )
    base.update(over)
    base.setdefault("expert_weight_dtype_bytes", base["weight_dtype_bytes"])
    return rmm.ModelMeta(**base)


def _perfmodel(meta=None, **over):
    kw = dict(card=MI325X_CARD, num_gpus=1, precision_tag="bf16", concurrency=8, isl=128, osl=64)
    kw.update(over)
    return rc.perfmodel_decode_tok_per_sec(
        meta=meta or _dense_meta(),
        target=rc.ComputeTarget(card=kw["card"], num_gpus=kw["num_gpus"], precision_tag=kw["precision_tag"]),
        shape=rc.DecodeShape(isl=kw["isl"], osl=kw["osl"], concurrency=kw["concurrency"]),
    )


# MI325X's memory bandwidth (GB/s) and bf16 vendor peak (TFLOPS), the hardware ``_perfmodel`` serves on by default.
_MI325X_BW, _MI325X_BF16 = 6144.0, 1307.4


def _attention_projections(batch: int) -> list[step.Op]:
    """``_dense_meta``'s q, k, v and o projections: 8 query heads and 2 KV heads of 64 over a 512 residual, 4 layers."""
    return [
        step.gemm(m=batch, k=512, n=512, weight_bpe=2.0, act_bpe=2.0, repeat=4),
        step.gemm(m=batch, k=512, n=128, weight_bpe=2.0, act_bpe=2.0, repeat=4),
        step.gemm(m=batch, k=512, n=128, weight_bpe=2.0, act_bpe=2.0, repeat=4),
        step.gemm(m=batch, k=512, n=512, weight_bpe=2.0, act_bpe=2.0, repeat=4),
    ]


def _attention_and_lm_head(batch: int, *, vocab: int = 32000) -> list[step.Op]:
    """Per layer, attention over the average KV length (128 + 64 / 2); once per step, the lm_head."""
    attention = step.decode_attention(batch=batch, heads=8, kv_heads=2, head_dim=64, kv_len=160, act_bpe=2.0, repeat=4)
    lm_head = [step.gemm(m=batch, k=512, n=vocab, weight_bpe=2.0, act_bpe=2.0, repeat=1)] if vocab else []
    return [attention, *lm_head]


def _dense_forward(batch: int, *, vocab: int = 32000) -> list[step.Op]:
    """``_dense_meta``'s decode step: q/k/v/o and gate/up/down in each of 4 layers, attention, the lm_head."""
    ffn = [
        step.gemm(m=batch, k=512, n=1024, weight_bpe=2.0, act_bpe=2.0, repeat=4),
        step.gemm(m=batch, k=512, n=1024, weight_bpe=2.0, act_bpe=2.0, repeat=4),
        step.gemm(m=batch, k=1024, n=512, weight_bpe=2.0, act_bpe=2.0, repeat=4),
    ]
    return [*_attention_projections(batch), *ffn, *_attention_and_lm_head(batch, vocab=vocab)]


def test_perfmodel_breaks_a_dense_forward_into_its_operators():
    expected = step.ceiling(_dense_forward(8), batch=8, bandwidth_gbps=_MI325X_BW, peak_tflops=_MI325X_BF16)

    assert _perfmodel() == pytest.approx(expected)


def test_perfmodel_charges_each_operator_its_slower_side():
    """At 4096 sequences q, o, the FFN and the lm_head are compute-bound while k, v and attention stay memory-bound."""
    expected = step.ceiling(_dense_forward(4096), batch=4096, bandwidth_gbps=_MI325X_BW, peak_tflops=_MI325X_BF16)

    assert _perfmodel(concurrency=4096) == pytest.approx(expected)


def test_perfmodel_reads_the_card_bandwidth_and_vendor_peak():
    expected = step.ceiling(_dense_forward(8), batch=8, bandwidth_gbps=8000.0, peak_tflops=2516.6)

    assert _perfmodel(card=MI355X_CARD) == pytest.approx(expected)


def test_perfmodel_routes_a_moe_model_through_the_fused_expert_op():
    """A MoE model replaces the three dense FFN GEMMs with one fused op over the experts its tokens activate."""
    meta = _dense_meta(num_experts=8, experts_per_tok=2, moe_intermediate_size=256)
    experts = rc._MoeShape(M=8, K=512, N=256, num_experts=8, topk=2)
    ops = [
        *_attention_projections(8),
        step.moe(experts, weight_bpe=2.0, act_bpe=2.0, repeat=4),
        *_attention_and_lm_head(8),
    ]

    assert _perfmodel(meta) == pytest.approx(
        step.ceiling(ops, batch=8, bandwidth_gbps=_MI325X_BW, peak_tflops=_MI325X_BF16)
    )


def test_perfmodel_scales_the_hardware_by_the_gpu_count():
    expected = step.ceiling(_dense_forward(8), batch=8, bandwidth_gbps=4 * _MI325X_BW, peak_tflops=4 * _MI325X_BF16)

    assert _perfmodel(num_gpus=4) == pytest.approx(expected)


def test_perfmodel_declines_what_it_cannot_model():
    assert _perfmodel(_dense_meta(hidden_size=0)) == 0.0
    assert _perfmodel(_dense_meta(num_attention_heads=0)) == 0.0
    assert _perfmodel(_dense_meta(num_layers=0)) == 0.0
    # No card, a card that reports no bandwidth, and a precision the card has no peak at.
    assert _perfmodel(card=None) == 0.0
    assert _perfmodel(card=dataclasses.replace(MI325X_CARD, memory_bandwidth_gbps=None)) == 0.0
    assert _perfmodel(precision_tag="int3") == 0.0


def test_perfmodel_drops_the_lm_head_when_the_vocab_is_unknown():
    expected = step.ceiling(_dense_forward(8, vocab=0), batch=8, bandwidth_gbps=_MI325X_BW, peak_tflops=_MI325X_BF16)

    assert _perfmodel(_dense_meta(vocab_size=0)) == pytest.approx(expected)


# ---- load_model_meta ----


def _write_model(dir_path: Path, cfg: dict, *, weight_bytes: int = 4096) -> Path:
    """Write a minimal local HF model dir: config.json + one weight shard."""
    dir_path.mkdir(parents=True, exist_ok=True)
    (dir_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    # Sparse: the reader only stats the shard, and a checkpoint-sized one must not fill the runner's memory or disk.
    with (dir_path / "model.safetensors").open("wb") as shard:
        shard.truncate(weight_bytes)
    return dir_path


_DENSE_CFG = {
    "num_hidden_layers": 4,
    "hidden_size": 512,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "intermediate_size": 1024,
    "vocab_size": 32000,
    "torch_dtype": "bfloat16",
}


def test_load_model_meta_reads_the_dense_shape(tmp_path):
    meta = rmm.load_model_meta(_write_model(tmp_path / "m", _DENSE_CFG, weight_bytes=8192))

    assert meta.weight_bytes == 8192
    assert (meta.num_layers, meta.num_kv_heads, meta.hidden_size) == (4, 2, 512)
    assert meta.head_dim == 512 // 8
    assert meta.weight_dtype_bytes == 2.0
    # Dense: no expert decomposition, so the whole weight set is active.
    assert (meta.num_experts, meta.expert_weight_bytes) == (0, 0)
    assert meta.active_weight_bytes == meta.weight_bytes


def test_load_model_meta_prefers_the_safetensors_index_over_the_shard_sizes(tmp_path):
    """The index records the byte-exact total; the shards on disk may be sparse."""
    d = _write_model(tmp_path / "m", _DENSE_CFG, weight_bytes=10)
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 123456}}), encoding="utf-8")
    assert rmm.load_model_meta(d).weight_bytes == 123456


def test_load_model_meta_falls_back_when_the_index_is_unusable(tmp_path):
    d = _write_model(tmp_path / "m", _DENSE_CFG, weight_bytes=777)
    (d / "model.safetensors.index.json").write_text("{not json", encoding="utf-8")
    assert rmm.load_model_meta(d).weight_bytes == 777


def test_load_model_meta_takes_the_head_dim_the_config_states(tmp_path):
    """An explicit head_dim wins over hidden_size / heads, which need not divide."""
    cfg = {**_DENSE_CFG, "head_dim": 128}
    assert rmm.load_model_meta(_write_model(tmp_path / "m", cfg)).head_dim == 128


def test_load_model_meta_treats_a_missing_kv_head_count_as_multi_head(tmp_path):
    cfg = {k: v for k, v in _DENSE_CFG.items() if k != "num_key_value_heads"}
    assert rmm.load_model_meta(_write_model(tmp_path / "m", cfg)).num_kv_heads == 8


def test_load_model_meta_sizes_weights_by_the_quantization_method(tmp_path):
    """quant_method outranks torch_dtype: the checkpoint is stored quantized."""
    cfg = {**_DENSE_CFG, "quantization_config": {"quant_method": "fp8"}}
    assert rmm.load_model_meta(_write_model(tmp_path / "m", cfg)).weight_dtype_bytes == 1.0


def test_load_model_meta_decomposes_a_moe_checkpoint(tmp_path):
    """Only the routed experts a token activates count toward its weight IO."""
    cfg = {
        **_DENSE_CFG,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 256,
    }
    meta = rmm.load_model_meta(_write_model(tmp_path / "m", cfg, weight_bytes=64 * 1024**2))

    assert (meta.num_experts, meta.experts_per_tok) == (8, 2)
    assert 0 < meta.expert_weight_bytes < meta.weight_bytes
    # Non-expert weights, plus the 2-of-8 share of the expert weights.
    assert meta.active_weight_bytes == (
        meta.weight_bytes - meta.expert_weight_bytes + int(2 / 8 * meta.expert_weight_bytes)
    )
    assert meta.active_weight_bytes < meta.weight_bytes


def test_load_model_meta_sizes_routed_experts_at_their_own_precision(tmp_path):
    """fp4 experts under an fp8 model: the global dtype would over-count them."""
    cfg = {
        **_DENSE_CFG,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 256,
        "quantization_config": {"quant_method": "fp8"},
        "expert_dtype": "fp4",
    }
    meta = rmm.load_model_meta(_write_model(tmp_path / "m", cfg, weight_bytes=64 * 1024**2))

    assert meta.weight_dtype_bytes == 1.0
    assert meta.expert_weight_dtype_bytes == 0.5
    assert meta.expert_weight_bytes > 0


@pytest.mark.parametrize(
    ("spelled", "expected"),
    [({"moe_topk": 2}, 2), ({"num_experts_per_tok": 2, "top_k_experts": 6}, 2)],
    ids=["moe-topk-alias", "canonical-spelling-wins"],
)
def test_load_model_meta_reads_experts_per_token_across_its_spellings(tmp_path, spelled, expected):
    cfg = {**_DENSE_CFG, "num_experts": 8, "moe_intermediate_size": 256, **spelled}
    meta = rmm.load_model_meta(_write_model(tmp_path / "m", cfg, weight_bytes=64 * 1024**2))

    assert meta.experts_per_tok == expected


#: The Quark MXFP4 shape, verbatim from
#: ``Qwen3.8-2.4T-A95B-Quark-MXFP4/config.json``: ``quant_method`` names the
#: toolkit, and the weight precision sits on the nested global weight spec.
_QUARK_MXFP4_QUANT_CFG = {
    "quant_method": "quark",
    "quant_mode": "eager_mode",
    "global_quant_config": {
        "input_tensors": {"dtype": "fp4", "is_dynamic": True, "group_size": 32},
        "weight": {"dtype": "fp4", "is_dynamic": False, "qscheme": "per_group", "group_size": 32},
        "output_tensors": None,
    },
    "layer_quant_config": {},
}


def test_quant_config_weight_bytes_reads_the_nested_quark_weight_spec():
    """quant_method says "quark"; only the nested weight spec names the precision."""
    assert rmm._resolve_quant_config_weight_bytes(_QUARK_MXFP4_QUANT_CFG) == 0.5


def test_quant_config_weight_bytes_still_takes_a_precision_named_method():
    """The flat HF form keeps working: the method itself is the precision."""
    assert rmm._resolve_quant_config_weight_bytes({"quant_method": "fp8"}) == 1.0
    # ``awq``/``gptq`` name a 4-bit method the dtype table does not carry.
    assert rmm._resolve_quant_config_weight_bytes({"quant_method": "awq"}) == 0.5


def test_quant_config_weight_bytes_reads_compressed_tensors_bit_widths():
    cfg = {"quant_method": "compressed-tensors", "config_groups": {"group_0": {"weights": {"num_bits": 4}}}}
    assert rmm._resolve_quant_config_weight_bytes(cfg) == 0.5


def test_quant_config_weight_bytes_takes_the_precision_most_groups_agree_on():
    """Per-layer groups need not agree, and dict order must not decide."""
    cfg = {
        "quant_method": "quark",
        "layer_quant_config": {
            "*.self_attn.q_proj": {"weight": {"dtype": "fp8"}},
            "*.mlp.experts.*": {"weight": {"dtype": "fp4"}},
            "*.mlp.experts.down_proj": {"weight": {"dtype": "fp4"}},
        },
    }
    assert rmm._resolve_quant_config_weight_bytes(cfg) == 0.5
    # Same groups, opposite majority -> opposite answer, from the counts alone.
    cfg["layer_quant_config"]["*.mlp.experts.*"] = {"weight": {"dtype": "fp8"}}
    cfg["layer_quant_config"]["*.mlp.experts.down_proj"] = {"weight": {"dtype": "fp8"}}
    assert rmm._resolve_quant_config_weight_bytes(cfg) == 1.0


def test_quant_config_weight_bytes_breaks_a_tie_toward_the_wider_type():
    # Undercounting weight bytes raises the roofline and reports a real regression as "already at ceiling", so a tie
    # resolves upward.
    cfg = {
        "quant_method": "quark",
        "layer_quant_config": {
            "a": {"weight": {"dtype": "fp4"}},
            "b": {"weight": {"dtype": "fp8"}},
        },
    }
    assert rmm._resolve_quant_config_weight_bytes(cfg) == 1.0


def test_a_whole_checkpoint_scope_still_outranks_the_per_group_ones():
    cfg = {
        "quant_method": "quark",
        "global_quant_config": {"weight": {"dtype": "fp4"}},
        "layer_quant_config": {"a": {"weight": {"dtype": "fp8"}}, "b": {"weight": {"dtype": "fp8"}}},
    }
    assert rmm._resolve_quant_config_weight_bytes(cfg) == 0.5


@pytest.mark.parametrize("quant_cfg", [None, {}, "fp8", {"quant_method": "unknown-toolkit"}])
def test_quant_config_weight_bytes_is_silent_without_a_decisive_signal(quant_cfg):
    """No signal returns 0.0 so the caller falls back to the checkpoint dtype."""
    assert rmm._resolve_quant_config_weight_bytes(quant_cfg) == 0.0


def test_quant_config_weight_bytes_knows_mxfp8():
    """MiniMax-M3-MXFP8 names the method ``mxfp8`` with no nested weight spec."""
    assert rmm._resolve_quant_config_weight_bytes({"quant_method": "mxfp8"}) == 1.0


def test_moe_hidden_size_prefers_the_latent_expert_width():
    """Kimi-K3 runs its experts at ``routed_expert_hidden_size``, not ``hidden_size``."""
    assert rmm._derive_moe_hidden_size({"hidden_size": 7168, "routed_expert_hidden_size": 3584}) == 3584


def test_moe_hidden_size_falls_back_to_the_residual_width():
    assert rmm._derive_moe_hidden_size({"hidden_size": 7168}) == 7168


def test_moe_decomposition_reads_a_gemma_style_topk_alias():
    """Regression: ``top_k_experts`` read as 0 degraded a 128-expert model to dense."""
    cfg = {
        "num_experts": 128,
        "top_k_experts": 8,
        "hidden_size": 2816,
        "num_hidden_layers": 30,
        "moe_intermediate_size": 704,
    }
    _, total, experts, per_tok = rmm._compute_expert_decomposition(cfg, weight_bytes=51_611_872_412, expert_bpe=2.0)
    assert (experts, per_tok) == (128, 8)
    assert total == 30 * 128 * 3 * 2816 * 704 * 2


def test_moe_decomposition_sizes_latent_experts_at_their_own_width():
    """Sizing Kimi-K3's experts at hidden_size doubles them past the checkpoint."""
    cfg = {
        "num_experts": 896,
        "num_experts_per_token": 16,
        "hidden_size": 7168,
        "routed_expert_hidden_size": 3584,
        "num_hidden_layers": 93,
        "moe_intermediate_size": 3072,
    }
    weight_bytes = 1_560_860_324_864
    _, total, experts, _ = rmm._compute_expert_decomposition(cfg, weight_bytes=weight_bytes, expert_bpe=0.5)
    assert experts == 896
    assert total == int(93 * 896 * 3 * 3584 * 3072 * 0.5)
    # The residual width would overshoot the checkpoint and safe-degrade.
    wide = {k: v for k, v in cfg.items() if k != "routed_expert_hidden_size"}
    assert rmm._compute_expert_decomposition(wide, weight_bytes=weight_bytes, expert_bpe=0.5)[2] == 0


def test_perfmodel_sizes_the_moe_op_at_the_latent_expert_width(tmp_path):
    """A narrower expert width must shrink the MoE op, not just the guard math."""

    def _ceiling(moe_hidden):
        meta = rmm.ModelMeta(
            weight_bytes=1_000_000,
            num_layers=4,
            num_kv_heads=2,
            head_dim=64,
            weight_dtype_bytes=0.5,
            num_experts=128,
            experts_per_tok=8,
            expert_weight_dtype_bytes=0.5,
            hidden_size=4096,
            moe_intermediate_size=1024,
            moe_hidden_size=moe_hidden,
            vocab_size=32000,
            num_attention_heads=8,
        )
        return rc.perfmodel_decode_tok_per_sec(
            meta=meta,
            target=rc.ComputeTarget(card=MI355X_CARD, num_gpus=1, precision_tag="mxfp4"),
            shape=rc.DecodeShape(isl=1024, osl=128, concurrency=8),
        )

    def _expected(moe_hidden):
        experts = rc._MoeShape(M=8, K=moe_hidden, N=1024, num_experts=128, topk=8)
        ops = [
            step.gemm(m=8, k=4096, n=512, weight_bpe=0.5, act_bpe=2.0, repeat=4),
            step.gemm(m=8, k=4096, n=128, weight_bpe=0.5, act_bpe=2.0, repeat=4),
            step.gemm(m=8, k=4096, n=128, weight_bpe=0.5, act_bpe=2.0, repeat=4),
            step.gemm(m=8, k=512, n=4096, weight_bpe=0.5, act_bpe=2.0, repeat=4),
            step.moe(experts, weight_bpe=0.5, act_bpe=2.0, repeat=4),
            step.gemm(m=8, k=4096, n=32000, weight_bpe=0.5, act_bpe=2.0, repeat=1),
            step.decode_attention(batch=8, heads=8, kv_heads=2, head_dim=64, kv_len=1088, act_bpe=2.0, repeat=4),
        ]
        return step.ceiling(ops, batch=8, bandwidth_gbps=8000.0, peak_tflops=10066.3)

    assert _ceiling(2048) == pytest.approx(_expected(2048))
    # 0 means "unset", which must behave exactly like the residual width.
    assert _ceiling(0) == pytest.approx(_expected(4096))
    assert _ceiling(4096) == pytest.approx(_expected(4096))


def test_load_model_meta_keeps_a_quark_moe_checkpoint_decomposed(tmp_path):
    """Regression: reading only ``quant_method`` sized MXFP4 experts at bf16."""
    cfg = {
        **_DENSE_CFG,
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "moe_intermediate_size": 2048,
        "quantization_config": _QUARK_MXFP4_QUANT_CFG,
    }
    # Sized as the real checkpoint is: fp4 experts fit, bf16 experts would not.
    expert_elems = 4 * 512 * 3 * 512 * 2048  # layers * experts * 3 * hidden * moe_inter
    weight_bytes = int(expert_elems * 0.5 * 1.15)
    meta = rmm.load_model_meta(_write_model(tmp_path / "m", cfg, weight_bytes=weight_bytes))

    assert meta.weight_dtype_bytes == 0.5
    assert (meta.num_experts, meta.experts_per_tok) == (512, 10)
    assert meta.moe_intermediate_size == 2048
    assert meta.expert_weight_bytes == int(expert_elems * 0.5)
    # At bf16 the same config degrades to dense, which is the bug being pinned.
    assert rmm._compute_expert_decomposition(cfg, weight_bytes=weight_bytes, expert_bpe=2.0) == (
        weight_bytes,
        0,
        0,
        0,
    )


def test_perfmodel_attributes_the_moe_ffn_for_a_quark_checkpoint(tmp_path):
    """The experts are read at fp4 once per layer, with no dense gate/up/down double-counting the FFN."""
    cfg = {
        **_DENSE_CFG,
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "moe_intermediate_size": 2048,
        "quantization_config": _QUARK_MXFP4_QUANT_CFG,
    }
    expert_elems = 4 * 512 * 3 * 512 * 2048
    meta = rmm.load_model_meta(_write_model(tmp_path / "m", cfg, weight_bytes=int(expert_elems * 0.5 * 1.15)))
    ceiling = rc.perfmodel_decode_tok_per_sec(
        meta=meta,
        target=rc.ComputeTarget(card=MI355X_CARD, num_gpus=8, precision_tag="mxfp4"),
        shape=rc.DecodeShape(isl=8192, osl=1024, concurrency=64),
    )

    experts = rc._MoeShape(M=64, K=512, N=2048, num_experts=512, topk=10)
    ops = [
        step.gemm(m=64, k=512, n=512, weight_bpe=0.5, act_bpe=2.0, repeat=4),
        step.gemm(m=64, k=512, n=128, weight_bpe=0.5, act_bpe=2.0, repeat=4),
        step.gemm(m=64, k=512, n=128, weight_bpe=0.5, act_bpe=2.0, repeat=4),
        step.gemm(m=64, k=512, n=512, weight_bpe=0.5, act_bpe=2.0, repeat=4),
        step.moe(experts, weight_bpe=0.5, act_bpe=2.0, repeat=4),
        step.gemm(m=64, k=512, n=32000, weight_bpe=0.5, act_bpe=2.0, repeat=1),
        step.decode_attention(batch=64, heads=8, kv_heads=2, head_dim=64, kv_len=8704, act_bpe=2.0, repeat=4),
    ]
    assert ceiling == pytest.approx(step.ceiling(ops, batch=64, bandwidth_gbps=8 * 8000.0, peak_tflops=8 * 10066.3))


def test_moe_decomposition_degrades_when_the_experts_exceed_the_checkpoint():
    """An implausible decomposition is dropped rather than published."""
    cfg = {
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "hidden_size": 512,
        "num_hidden_layers": 4,
        "moe_intermediate_size": 256,
    }
    active, total, experts, per_tok = rmm._compute_expert_decomposition(cfg, weight_bytes=1024, expert_bpe=2.0)
    assert (active, total, experts, per_tok) == (1024, 0, 0, 0)


@pytest.mark.parametrize(
    "cfg",
    [
        {"num_experts": 0, "num_experts_per_tok": 2},
        {"num_experts": 8, "num_experts_per_tok": 0},
        {"num_experts": 8, "num_experts_per_tok": 2, "hidden_size": 0},
    ],
)
def test_moe_decomposition_needs_a_complete_config(cfg):
    assert rmm._compute_expert_decomposition(cfg, weight_bytes=999, expert_bpe=2.0) == (999, 0, 0, 0)


def test_load_model_meta_declines_an_unreadable_model(tmp_path):
    assert rmm.load_model_meta("") is None
    # A dir with a config but no weights, and one with weights but no config.
    no_weights = tmp_path / "a"
    no_weights.mkdir()
    (no_weights / "config.json").write_text(json.dumps(_DENSE_CFG), encoding="utf-8")
    assert rmm.load_model_meta(no_weights) is None

    no_config = tmp_path / "b"
    no_config.mkdir()
    (no_config / "model.safetensors").write_bytes(b"\0" * 16)
    assert rmm.load_model_meta(no_config) is None


def test_load_model_meta_declines_a_config_that_is_not_a_mapping(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "config.json").write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    (d / "model.safetensors").write_bytes(b"\0" * 16)
    assert rmm.load_model_meta(d) is None


# ---- runtime weight precision ----


def _load_small_moe_meta(tmp_path: Path, **over) -> rmm.ModelMeta:
    cfg = {
        **_DENSE_CFG,
        "num_hidden_layers": 2,
        "hidden_size": 16,
        "num_attention_heads": 4,
        "intermediate_size": 32,
        "vocab_size": 64,
        "num_experts": 4,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": 8,
        **over,
    }
    return rmm.load_model_meta(_write_model(tmp_path / "m", cfg, weight_bytes=16384))


def _small_moe_ceiling(*, weight_bpe: float, expert_bpe: float, act_bpe: float, peak_tflops: float) -> float:
    """One sequence through ``_load_small_moe_meta``'s two layers on an MI325X: 4 query and 2 KV heads of 4 over a 16
    residual, one of 4 experts of width 8 per token, a 64-token vocab, 160 KV tokens."""
    ops = [
        step.gemm(m=1, k=16, n=16, weight_bpe=weight_bpe, act_bpe=act_bpe, repeat=2),
        step.gemm(m=1, k=16, n=8, weight_bpe=weight_bpe, act_bpe=act_bpe, repeat=2),
        step.gemm(m=1, k=16, n=8, weight_bpe=weight_bpe, act_bpe=act_bpe, repeat=2),
        step.gemm(m=1, k=16, n=16, weight_bpe=weight_bpe, act_bpe=act_bpe, repeat=2),
        step.moe(rc._MoeShape(M=1, K=16, N=8, num_experts=4, topk=1), weight_bpe=expert_bpe, act_bpe=act_bpe, repeat=2),
        step.gemm(m=1, k=16, n=64, weight_bpe=weight_bpe, act_bpe=act_bpe, repeat=1),
        step.decode_attention(batch=1, heads=4, kv_heads=2, head_dim=4, kv_len=160, act_bpe=act_bpe, repeat=2),
    ]
    return step.ceiling(ops, batch=1, bandwidth_gbps=_MI325X_BW, peak_tflops=peak_tflops)


def test_a_uniform_moe_rescale_reaches_the_perfmodel(tmp_path):
    meta = _load_small_moe_meta(tmp_path)
    applied = rc.apply_runtime_dtype(meta, 1.0)

    # fp8 weight and expert reads, bf16 activation IO.
    assert _perfmodel(applied, concurrency=1, precision_tag="fp8") == pytest.approx(
        _small_moe_ceiling(weight_bpe=1.0, expert_bpe=1.0, act_bpe=2.0, peak_tflops=2614.9)
    )
    assert (meta.expert_weight_dtype_bytes, applied.expert_weight_dtype_bytes) == (2.0, 1.0)
    assert meta.expert_weight_bytes == 6144
    assert applied.weight_dtype_bytes == 1.0
    assert (applied.weight_bytes, applied.active_weight_bytes, applied.expert_weight_bytes) == (8192, 5888, 3072)
    assert rc.apply_runtime_dtype(applied, 1.0) == applied
    assert (meta.weight_bytes, meta.active_weight_bytes, meta.expert_weight_bytes) == (16384, 11776, 6144)


@pytest.mark.parametrize(
    ("weight_bpe", "expected_bytes", "act_bpe"),
    [(1.0, (8960, 7808, 1536), 2.0), (4.0, (31232, 30080, 1536), 4.0)],
    ids=["fp8", "fp32"],
)
def test_a_general_rescale_preserves_experts_stored_elsewhere(tmp_path, weight_bpe, expected_bytes, act_bpe):
    """A rescale names one precision, so it misses fp4 experts under bf16 attention."""
    meta = _load_small_moe_meta(tmp_path, expert_dtype="fp4")
    applied = rc.apply_runtime_dtype(meta, weight_bpe)

    assert (applied.weight_bytes, applied.active_weight_bytes, applied.expert_weight_bytes) == expected_bytes
    assert meta.expert_weight_dtype_bytes == applied.expert_weight_dtype_bytes == 0.5
    assert applied.expert_weight_bytes == meta.expert_weight_bytes
    assert applied.weight_dtype_bytes == weight_bpe
    assert rc.apply_runtime_dtype(applied, weight_bpe) == applied
    # Expert weights stay at fp4 either way; the other weights and the activation width follow the rescale.
    assert _perfmodel(meta, concurrency=1) == pytest.approx(
        _small_moe_ceiling(weight_bpe=2.0, expert_bpe=0.5, act_bpe=2.0, peak_tflops=_MI325X_BF16)
    )
    assert _perfmodel(applied, concurrency=1) == pytest.approx(
        _small_moe_ceiling(weight_bpe=weight_bpe, expert_bpe=0.5, act_bpe=act_bpe, peak_tflops=_MI325X_BF16)
    )


@pytest.mark.parametrize(("weight_bpe", "expected_bytes"), [(1.0, (8192, 5888, 3072)), (4.0, (32768, 23552, 12288))])
def test_declaring_the_experts_at_the_general_precision_is_not_a_second_precision(tmp_path, weight_bpe, expected_bytes):
    """A config that writes ``expert_dtype`` out and one that leaves it inherited describe one model."""
    inherited = _load_small_moe_meta(tmp_path / "inherited")
    declared = _load_small_moe_meta(tmp_path / "declared", expert_dtype="bfloat16")
    applied = [rc.apply_runtime_dtype(meta, weight_bpe) for meta in (inherited, declared)]
    sizes = [(m.weight_bytes, m.active_weight_bytes, m.expert_weight_bytes) for m in applied]
    assert sizes[0] == sizes[1] == expected_bytes
    assert _perfmodel(applied[0], concurrency=1) == _perfmodel(applied[1], concurrency=1)


def test_serving_a_checkpoint_at_its_own_dtype_preserves_its_moe_metadata(tmp_path):
    meta = _load_small_moe_meta(tmp_path, expert_dtype="fp4")

    assert rc.apply_runtime_dtype(meta, rc._served_weight_bytes(meta)) == meta


def test_a_prequantized_moe_checkpoint_is_served_at_its_own_bytes(tmp_path):
    meta = _load_small_moe_meta(tmp_path, quantization_config={"quant_method": "fp8"}, expert_dtype="fp4")

    assert rc._served_weight_bytes(meta) == 1.0
    assert meta.expert_weight_dtype_bytes == 0.5
    assert rc.apply_runtime_dtype(meta, 1.0) == meta


def test_rescaling_a_uniform_fp4_checkpoint_moves_its_experts_too(tmp_path):
    meta = _load_small_moe_meta(tmp_path, quantization_config={"quant_method": "fp4"})
    applied = rc.apply_runtime_dtype(meta, 1.0)

    assert (meta.expert_weight_dtype_bytes, applied.expert_weight_dtype_bytes) == (0.5, 1.0)
    assert (applied.weight_bytes, applied.active_weight_bytes, applied.expert_weight_bytes) == (32768, 30464, 3072)
    assert rc.apply_runtime_dtype(applied, 1.0) == applied


def test_a_rescale_still_scales_dense_weights():
    meta = _dense_meta(weight_bytes=16384, active_weight_bytes=16384)
    applied = rc.apply_runtime_dtype(meta, 1.0)

    assert applied.weight_dtype_bytes == 1.0
    assert applied.weight_bytes == 8192
    assert applied.active_weight_bytes == 8192
    assert applied.expert_weight_bytes == 0
    assert applied.expert_weight_dtype_bytes == 1.0
    assert rc.apply_runtime_dtype(applied, 1.0) == applied


@pytest.mark.parametrize(
    ("stored", "served", "tag"),
    [(4.0, 2.0, "bf16"), (2.0, 2.0, "bf16"), (1.0, 1.0, "fp8"), (0.5, 0.5, "fp4"), (0.0, 2.0, "bf16")],
    ids=["fp32", "bf16", "prequantized-fp8", "prequantized-fp4", "unknown"],
)
def test_the_server_reads_the_checkpoint_dtype_at_most_at_bf16(stored, served, tag):
    """With no quantization flag the server keeps a pre-quantized checkpoint's bytes and reads a wider one as bf16."""
    assert rc._served_weight_bytes(_dense_meta(weight_dtype_bytes=stored)) == served
    assert rc._compute_tag_for_bytes(served) == tag


# ---- the decode ceiling ----


def _shape() -> rc.DecodeShape:
    return rc.DecodeShape(isl=128, osl=64, concurrency=8)


def test_the_decode_ceiling_is_the_perfmodels(tmp_path):
    model = _write_model(tmp_path / "m", _DENSE_CFG, weight_bytes=8 * 1024**2)
    ceiling = rc.decode_ceiling_tok_per_sec(str(model), card=MI325X_CARD, precision="", tp=1, shape=_shape())

    target = rc.ComputeTarget(card=MI325X_CARD, num_gpus=1, precision_tag="bf16")
    assert ceiling > 0
    assert ceiling == rc.perfmodel_decode_tok_per_sec(meta=rmm.load_model_meta(model), target=target, shape=_shape())


@pytest.mark.parametrize("card", [None, dataclasses.replace(MI325X_CARD, memory_bandwidth_gbps=None)])
def test_a_card_that_reports_no_bandwidth_has_no_ceiling(tmp_path, card):
    """The compute side alone would pass a memory-bound run off as compute-bound."""
    model = _write_model(tmp_path / "m", _DENSE_CFG, weight_bytes=8 * 1024**2)

    assert rc.decode_ceiling_tok_per_sec(str(model), card=card, precision="", tp=1, shape=_shape()) == 0.0


def test_there_is_no_ceiling_when_the_model_is_unreadable(tmp_path):
    ceiling = rc.decode_ceiling_tok_per_sec(
        str(tmp_path / "absent"), card=MI325X_CARD, precision="", tp=1, shape=_shape()
    )

    assert ceiling == 0.0


def test_the_legacy_ceiling_takes_the_lower_side():
    assert rc._lower_known(100.0, 250.0) == 100.0
    assert rc._lower_known(400.0, 250.0) == 250.0


@pytest.mark.parametrize("mem, cmp", [(0.0, 250.0), (100.0, 0.0), (0.0, 0.0)])
def test_the_legacy_ceiling_ignores_a_projection_it_could_not_compute(mem, cmp):
    """A zero is 'unknown', not 'infinitely slow'; it must not win the min."""
    assert rc._lower_known(mem, cmp) == max(mem, cmp)


def test_compute_peak_is_the_card_vendor_peak():
    target = rc.ComputeTarget(card=MI325X_CARD, num_gpus=1, precision_tag="bf16")

    assert rc._compute_peak(target) == 1307.4
    assert rc._compute_peak(dataclasses.replace(target, card=None)) == 0.0


@pytest.mark.parametrize(
    ("tag", "precision"),
    [
        ("bfloat16", "bf16"),
        ("float16", "fp16"),
        ("float8_e4m3fn", "fp8"),
        ("float8_e5m2", "fp8"),
        ("FP8", "fp8"),
        ("float32", "fp32"),
        ("mxfp4", "fp4"),
        ("float4", "fp4"),
    ],
)
def test_each_spelling_of_a_precision_reads_the_peak_at_that_precision(tag, precision):
    target = rc.ComputeTarget(card=MI355X_CARD, num_gpus=1, precision_tag=tag)
    assert rc._compute_peak(target) == MI355X_CARD.peak_tflops(precision)


def test_compute_compute_bound_ceiling_fallback_and_degrade_to_zero():
    target = rc.ComputeTarget(card=MI325X_CARD, num_gpus=2, precision_tag="bf16")

    active = 1_000_000_000
    weight = 9_000_000_000
    expected = (1307.4 * 1e12 * 2) / (2.0 * active / 2.0)
    got = rc.compute_compute_bound_ceiling_tok_per_sec(
        target, active_weight_bytes=active, weight_bytes=weight, weight_dtype_bytes=2.0
    )
    assert got == pytest.approx(expected)

    # active→total-weight fallback (active_weight_bytes=0 falls back to weight_bytes).
    fallback = rc.compute_compute_bound_ceiling_tok_per_sec(
        target, active_weight_bytes=0, weight_bytes=weight, weight_dtype_bytes=2.0
    )
    assert fallback == pytest.approx((1307.4 * 1e12 * 2) / (2.0 * weight / 2.0))

    one_gpu = dataclasses.replace(target, num_gpus=1)
    without_card = dataclasses.replace(one_gpu, card=None)
    assert (
        rc.compute_compute_bound_ceiling_tok_per_sec(
            without_card, active_weight_bytes=active, weight_bytes=weight, weight_dtype_bytes=2.0
        )
        == 0.0
    )
    assert (
        rc.compute_compute_bound_ceiling_tok_per_sec(
            one_gpu, active_weight_bytes=0, weight_bytes=0, weight_dtype_bytes=2.0
        )
        == 0.0
    )
    assert (
        rc.compute_compute_bound_ceiling_tok_per_sec(
            one_gpu, active_weight_bytes=active, weight_bytes=weight, weight_dtype_bytes=0.0
        )
        == 0.0
    )


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("fp8_e4m3", 1.0),
        ("fp8_e5m2", 1.0),
        ("nvfp4", 0.5),
        ("int8", 1.0),
        ("w8a8_int8", 1.0),
        ("int4", 0.5),
        ("awq", 0.5),
        ("gptq", 0.5),
    ],
)
def test_a_nested_spec_reads_the_quant_only_tags_too(tag, expected):
    """The nested path must consult both tables, exactly as the flat one does."""
    cfg = {"quant_method": "quark", "global_quant_config": {"weight": {"dtype": tag}}}
    assert rmm._resolve_quant_config_weight_bytes(cfg) == expected


def test_num_bits_still_wins_when_the_tag_is_unknown():
    cfg = {"quant_method": "quark", "global_quant_config": {"weight": {"dtype": "some_new_format", "num_bits": 6}}}
    assert rmm._resolve_quant_config_weight_bytes(cfg) == 0.75
