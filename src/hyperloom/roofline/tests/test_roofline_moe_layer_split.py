"""A MoE checkpoint is not MoE in every layer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperloom.roofline import roofline_ceiling as rc
from hyperloom.roofline import roofline_model_meta as rmm
from hyperloom.roofline.tests import _decode_step as step
from hyperloom.tests.session_fixtures import MI355X_CARD


def _split(cfg: dict, layers: int, experts: int) -> tuple[int, int]:
    return rmm._derive_moe_layer_counts(cfg, layers, experts)


class TestTheLayerSplit:
    def test_a_dense_model_is_all_dense_ffn(self):
        assert _split({}, 32, 0) == (0, 32)

    def test_a_moe_model_with_no_dense_prefix_is_all_moe(self):
        assert _split({}, 32, 128) == (32, 0)

    def test_glm_5_3_flash(self):
        # 45 layers, first_k_dense_replace=3.
        assert _split({"first_k_dense_replace": 3}, 45, 288) == (42, 3)

    def test_glm_5_3(self):
        # 78 layers, first_k_dense_replace=3, moe_layer_freq=1.
        assert _split({"first_k_dense_replace": 3, "moe_layer_freq": 1}, 78, 256) == (75, 3)

    def test_a_per_layer_freq_list_is_counted_directly(self):
        cfg = {"moe_layer_freq": [0, 0, 1, 1, 1, 0]}
        assert _split(cfg, 6, 64) == (3, 3)

    def test_an_integer_stride_applies_after_the_dense_prefix(self):
        # Layers 0-1 dense, then every 2nd layer (2, 4, 6) is MoE.
        assert _split({"first_k_dense_replace": 2, "moe_layer_freq": 2}, 8, 64) == (3, 5)

    def test_qwen_spells_the_stride_decoder_sparse_step(self):
        assert _split({"decoder_sparse_step": 2}, 8, 64) == (4, 4)

    def test_the_stride_is_phased_on_the_absolute_layer_index(self):
        # Both upstreams phase on layer_idx, not on the offset from the dense prefix.
        assert _split({"first_k_dense_replace": 3, "moe_layer_freq": 2}, 8, 64) == (2, 6)

    def test_qwen_counts_from_one_not_zero(self):
        # Qwen3-MoE: (layer_idx + 1) % decoder_sparse_step == 0, so with stride 3 over 8 layers it is 2, 5 -- the
        # shifted-by-one set of 0, 3, 6.
        assert _split({"decoder_sparse_step": 3}, 8, 64) == (2, 6)

    def test_mlp_only_layers_stay_dense(self):
        assert _split({"mlp_only_layers": [0, 1]}, 8, 64) == (6, 2)

    @pytest.mark.parametrize(
        "cfg,layers",
        [
            ({"first_k_dense_replace": 3}, 45),
            ({"first_k_dense_replace": 3, "moe_layer_freq": 1}, 78),
            ({"moe_layer_freq": [1, 0, 1, 0]}, 4),
            ({"first_k_dense_replace": 2, "decoder_sparse_step": 3}, 11),
        ],
    )
    def test_the_two_counts_always_sum_to_the_stack(self, cfg, layers):
        moe, dense = _split(cfg, layers, 64)
        assert moe + dense == layers

    def test_an_oversized_prefix_cannot_produce_negative_counts(self):
        assert _split({"first_k_dense_replace": 999}, 8, 64) == (0, 8)

    def test_a_boolean_freq_is_not_read_as_a_stride(self):
        # ``True`` is an int in Python; treating it as stride 1 would be right by accident, but treating ``False`` as
        # 0 would divide by zero.
        assert _split({"moe_layer_freq": False}, 8, 64) == (8, 0)


def _flash_meta(**over) -> rmm.ModelMeta:
    """GLM-5.3-Flash's real decoder shape."""
    base = dict(
        weight_bytes=64 * 1024**3,
        num_layers=45,
        num_kv_heads=8,
        head_dim=128,
        weight_dtype_bytes=2.0,
        expert_weight_dtype_bytes=2.0,
        num_experts=288,
        experts_per_tok=8,
        hidden_size=4096,
        intermediate_size=12288,
        moe_intermediate_size=2048,
        vocab_size=154880,
        num_attention_heads=32,
        moe_layers=42,
        dense_ffn_layers=3,
    )
    base.update(over)
    return rmm.ModelMeta(**base)


def _step_seconds(meta) -> float:
    """The PerfModel's time for one decode step of the 8 sequences ``meta`` serves."""
    ceiling = rc.perfmodel_decode_tok_per_sec(
        meta=meta,
        target=rc.ComputeTarget(card=MI355X_CARD, num_gpus=1, precision_tag="bf16"),
        shape=rc.DecodeShape(isl=1024, osl=128, concurrency=8),
    )
    return 8 / ceiling


def _flash_step_seconds(*, moe_layers: int, dense_ffn_layers: int) -> float:
    """``_flash_meta``'s decode step written out: q/k/v/o and attention in all 45 layers, gate/up/down in the dense
    ones, the fused experts in the MoE ones and the lm_head once."""
    experts = rc._MoeShape(M=8, K=4096, N=2048, num_experts=288, topk=8)
    ops = [
        step.gemm(m=8, k=4096, n=4096, weight_bpe=2.0, act_bpe=2.0, repeat=45),
        step.gemm(m=8, k=4096, n=1024, weight_bpe=2.0, act_bpe=2.0, repeat=45),
        step.gemm(m=8, k=4096, n=1024, weight_bpe=2.0, act_bpe=2.0, repeat=45),
        step.gemm(m=8, k=4096, n=4096, weight_bpe=2.0, act_bpe=2.0, repeat=45),
        step.gemm(m=8, k=4096, n=12288, weight_bpe=2.0, act_bpe=2.0, repeat=dense_ffn_layers),
        step.gemm(m=8, k=4096, n=12288, weight_bpe=2.0, act_bpe=2.0, repeat=dense_ffn_layers),
        step.gemm(m=8, k=12288, n=4096, weight_bpe=2.0, act_bpe=2.0, repeat=dense_ffn_layers),
        step.moe(experts, weight_bpe=2.0, act_bpe=2.0, repeat=moe_layers),
        step.gemm(m=8, k=4096, n=154880, weight_bpe=2.0, act_bpe=2.0, repeat=1),
        step.decode_attention(batch=8, heads=32, kv_heads=8, head_dim=128, kv_len=1088, act_bpe=2.0, repeat=45),
    ]
    return 8 / step.ceiling(ops, batch=8, bandwidth_gbps=8000.0, peak_tflops=2516.6)


class TestThePerfModelUsesTheSplit:
    def test_a_moe_model_with_a_dense_prefix_gets_both_ffns(self):
        # The three layers that are genuinely dense were silently dropped.
        assert _step_seconds(_flash_meta()) == pytest.approx(_flash_step_seconds(moe_layers=42, dense_ffn_layers=3))

    @pytest.mark.parametrize("moe_layers", [39, 42, 45])
    def test_the_moe_op_is_charged_to_moe_layers_only(self, moe_layers):
        assert _step_seconds(_flash_meta(moe_layers=moe_layers, dense_ffn_layers=0)) == pytest.approx(
            _flash_step_seconds(moe_layers=moe_layers, dense_ffn_layers=0)
        )

    @pytest.mark.parametrize("dense_ffn_layers", [0, 3, 6])
    def test_the_dense_ffn_is_charged_to_the_prefix_only(self, dense_ffn_layers):
        assert _step_seconds(_flash_meta(dense_ffn_layers=dense_ffn_layers)) == pytest.approx(
            _flash_step_seconds(moe_layers=42, dense_ffn_layers=dense_ffn_layers)
        )

    @pytest.mark.parametrize(("moe_layers", "dense_ffn_layers"), [(42, 3), (30, 15)])
    def test_attention_still_repeats_over_every_layer(self, moe_layers, dense_ffn_layers):
        # Every layer has attention regardless of its FFN kind; the FFN split must not drag it along.
        assert _step_seconds(_flash_meta(moe_layers=moe_layers, dense_ffn_layers=dense_ffn_layers)) == pytest.approx(
            _flash_step_seconds(moe_layers=moe_layers, dense_ffn_layers=dense_ffn_layers)
        )

    def test_an_undecided_split_keeps_the_previous_behaviour(self):
        """A hand-built ModelMeta with neither count set must not change: a MoE model, no dense FFN."""
        undecided = _flash_meta(moe_layers=0, dense_ffn_layers=0)

        assert _step_seconds(undecided) == _step_seconds(_flash_meta(moe_layers=45, dense_ffn_layers=0))

    def test_a_dense_model_is_unaffected(self):
        dense = rmm.ModelMeta(
            weight_bytes=16 * 1024**3,
            num_layers=32,
            num_kv_heads=8,
            head_dim=128,
            weight_dtype_bytes=2.0,
            expert_weight_dtype_bytes=2.0,
            hidden_size=4096,
            intermediate_size=11008,
            vocab_size=32000,
            num_attention_heads=32,
            dense_ffn_layers=32,
        )
        undecided = rmm.ModelMeta(**{**dense.__dict__, "dense_ffn_layers": 0})

        assert _step_seconds(dense) == _step_seconds(undecided)


def _write_config(root: Path, cfg: dict, total_size: int) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}}), encoding="utf-8"
    )
    return root


class TestLoadModelMetaFillsTheSplit:
    def test_the_dense_prefix_reaches_the_meta(self, tmp_path):
        root = _write_config(
            tmp_path / "glm",
            {
                "num_hidden_layers": 45,
                "first_k_dense_replace": 3,
                "n_routed_experts": 288,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 2048,
                "intermediate_size": 12288,
                "hidden_size": 4096,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 154880,
                "torch_dtype": "bfloat16",
            },
            total_size=700 * 1024**3,
        )

        meta = rmm.load_model_meta(root)

        assert meta is not None
        assert (meta.moe_layers, meta.dense_ffn_layers) == (42, 3)

    def test_expert_bytes_are_charged_to_moe_layers_only(self, tmp_path):
        cfg = {
            "num_hidden_layers": 45,
            "n_routed_experts": 288,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 2048,
            "intermediate_size": 12288,
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 154880,
            "torch_dtype": "bfloat16",
        }
        total = 700 * 1024**3
        no_prefix = rmm.load_model_meta(_write_config(tmp_path / "a", cfg, total))
        prefix = rmm.load_model_meta(_write_config(tmp_path / "b", {**cfg, "first_k_dense_replace": 3}, total))

        assert no_prefix is not None and prefix is not None
        assert prefix.expert_weight_bytes == pytest.approx(no_prefix.expert_weight_bytes * 42 / 45, rel=1e-6)
        # Per-token active bytes go *up*, and that is the point.
        assert prefix.active_weight_bytes > no_prefix.active_weight_bytes

    def test_a_dense_checkpoint_reports_every_layer_as_dense_ffn(self, tmp_path):
        root = _write_config(
            tmp_path / "llama",
            {
                "num_hidden_layers": 32,
                "intermediate_size": 11008,
                "hidden_size": 4096,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "vocab_size": 32000,
                "torch_dtype": "bfloat16",
            },
            total_size=14 * 1024**3,
        )

        meta = rmm.load_model_meta(root)

        assert meta is not None
        assert (meta.moe_layers, meta.dense_ffn_layers) == (0, 32)
