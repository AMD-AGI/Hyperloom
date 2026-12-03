# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The bottom-up PerfModel roofline and the HF metadata it reads."""

from __future__ import annotations

import json
from pathlib import Path

import dataclasses

import pytest

from hyperloom.inference_optimizer import roofline_ceiling as rc
from hyperloom.inference_optimizer import roofline_model_meta as rmm
from hyperloom.orchestrator.tests._fixtures import MI325X_CARD, MI355X_CARD, publish_card


@pytest.fixture(autouse=True)
def _empty_tracelens_checkout(monkeypatch, tmp_path_factory):
    """A TraceLens checkout with no arch JSON, so a peak is measured only where a test plants one."""
    monkeypatch.setenv("TRACELENS_ROOT", str(tmp_path_factory.mktemp("tracelens")))


def _plant_arch_json(monkeypatch, root: Path, name: str, max_achievable_tflops: dict) -> None:
    """Make ``root`` the TraceLens checkout, its arch dir holding ``<name>.json`` with these measured peaks."""
    arch_dir = root / "TraceLens" / "Agent" / "Analysis" / "utils" / "arch"
    arch_dir.mkdir(parents=True, exist_ok=True)
    spec = {"name": name, "mem_bw_gbps": 6000, "max_achievable_tflops": max_achievable_tflops}
    (arch_dir / f"{name}.json").write_text(json.dumps(spec), encoding="utf-8")
    monkeypatch.setenv("TRACELENS_ROOT", str(root))


# ---- op formulas ----


def test_sdpa_flops_counts_both_matmuls():
    b, n_q, h_q, n_kv, h_kv, d = 2, 3, 8, 5, 2, 64
    expected = b * h_q * (2.0 * n_q * n_kv * d) * 2
    assert rc._sdpa_flops(rc._SdpaShape(b, n_q, h_q, n_kv, h_kv, d, d), causal=False) == expected


def test_sdpa_bytes_reads_kv_at_the_kv_head_count():
    """GQA is the point of the split: K/V are sized by H_KV, Q and out by H_Q."""
    b, n_q, h_q, n_kv, h_kv, d, bpe = 2, 3, 8, 5, 2, 64, 2.0
    expected = (b * n_q * h_q * d + b * n_kv * h_kv * d * 2 + b * n_q * h_q * d) * bpe
    assert rc._sdpa_bytes(rc._SdpaShape(b, n_q, h_q, n_kv, h_kv, d, d), bpe) == expected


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


# ---- compute_roofline_from_perfmodel ----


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
    kw = dict(card=MI325X_CARD, platform="mi325x", num_gpus=1, precision_tag="bf16", concurrency=8, isl=128, osl=64)
    kw.update(over)
    return rc.compute_roofline_from_perfmodel(
        meta=meta or _dense_meta(),
        target=rc.ComputeTarget(
            card=kw["card"], platform=kw["platform"], num_gpus=kw["num_gpus"], precision_tag=kw["precision_tag"]
        ),
        shape=rc.DecodeShape(isl=kw["isl"], osl=kw["osl"], concurrency=kw["concurrency"]),
    )


def test_perfmodel_breaks_a_dense_forward_into_its_operators():
    out = _perfmodel()
    assert out is not None
    names = [op.name for op in out.ops]
    assert names == ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head", "sdpa"]
    assert out.bound_kind in {"compute", "memory"}
    assert out.decode_tok_per_s > 0
    assert out.prefill_tok_per_s > 0


def test_perfmodel_op_shares_are_normalised_over_the_forward():
    out = _perfmodel()
    assert sum(op.pct_time for op in out.ops) == pytest.approx(1.0)
    assert all(op.time_s > 0 and op.flops > 0 and op.bytes_moved > 0 for op in out.ops)
    assert all(op.ai == pytest.approx(op.flops / op.bytes_moved) for op in out.ops)


def test_perfmodel_decode_sits_between_its_own_memory_and_compute_ceilings():
    """The roofline takes the slower side, so its rate is the lower of the two."""
    out = _perfmodel()
    assert out.decode_tok_per_s == pytest.approx(min(out.decode_mem_tok_per_s, out.decode_cmp_tok_per_s))
    slower = "memory" if out.decode_mem_tok_per_s <= out.decode_cmp_tok_per_s else "compute"
    assert out.bound_kind == slower


def test_perfmodel_reads_the_card_bandwidth_and_vendor_peak_when_tracelens_measured_none():
    out = _perfmodel(card=MI355X_CARD, platform="mi355x")

    assert out is not None
    assert out.hbm_bw_gbps == pytest.approx(8000.0)
    assert out.peak_achievable_tflops == pytest.approx(2516.6)


def test_perfmodel_scales_the_hardware_by_the_gpu_count():
    one, four = _perfmodel(num_gpus=1), _perfmodel(num_gpus=4)
    assert four.hbm_bw_gbps == one.hbm_bw_gbps * 4
    assert four.peak_achievable_tflops == one.peak_achievable_tflops * 4
    assert four.decode_tok_per_s > one.decode_tok_per_s


def test_perfmodel_declines_what_it_cannot_model():
    assert _perfmodel(_dense_meta(hidden_size=0)) is None
    assert _perfmodel(_dense_meta(num_attention_heads=0)) is None
    assert _perfmodel(_dense_meta(num_layers=0)) is None
    # No card, a card that reports no bandwidth, and a precision the card has no peak at.
    assert _perfmodel(card=None) is None
    assert _perfmodel(card=dataclasses.replace(MI325X_CARD, memory_bandwidth_gbps=None)) is None
    assert _perfmodel(precision_tag="int3") is None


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


def test_load_model_meta_falls_back_when_the_index_is_unusable(tmp_path):
    d = _write_model(tmp_path / "m", _DENSE_CFG, weight_bytes=777)
    (d / "model.safetensors.index.json").write_text("{not json", encoding="utf-8")
    assert rmm.load_model_meta(d).weight_bytes == 777


def test_load_model_meta_takes_the_head_dim_the_config_states(tmp_path):
    """An explicit head_dim wins over hidden_size / heads, which need not divide."""
    cfg = {**_DENSE_CFG, "head_dim": 128}
    assert rmm.load_model_meta(_write_model(tmp_path / "m", cfg)).head_dim == 128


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


def test_quant_config_weight_bytes_still_takes_a_precision_named_method():
    """The flat HF form keeps working: the method itself is the precision."""
    assert rmm._resolve_quant_config_weight_bytes({"quant_method": "fp8"}) == 1.0
    # ``awq``/``gptq`` name a 4-bit method the dtype table does not carry.
    assert rmm._resolve_quant_config_weight_bytes({"quant_method": "awq"}) == 0.5


def test_quant_config_weight_bytes_reads_compressed_tensors_bit_widths():
    cfg = {"quant_method": "compressed-tensors", "config_groups": {"group_0": {"weights": {"num_bits": 4}}}}
    assert rmm._resolve_quant_config_weight_bytes(cfg) == 0.5


@pytest.mark.parametrize("quant_cfg", [None, {}, "fp8", {"quant_method": "unknown-toolkit"}])
def test_quant_config_weight_bytes_is_silent_without_a_decisive_signal(quant_cfg):
    """No signal returns 0.0 so the caller falls back to the checkpoint dtype."""
    assert rmm._resolve_quant_config_weight_bytes(quant_cfg) == 0.0


def test_perfmodel_sizes_the_moe_op_at_the_latent_expert_width(tmp_path):
    """A narrower expert width must shrink the MoE op, not just the guard math."""

    def _breakdown(moe_hidden):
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
        b = rc.compute_roofline_from_perfmodel(
            meta=meta,
            target=rc.ComputeTarget(card=MI355X_CARD, platform="mi355x", num_gpus=1, precision_tag="mxfp4"),
            shape=rc.DecodeShape(isl=1024, osl=128, concurrency=8),
        )
        return next(o for o in b.ops if o.name == "moe_fused")

    assert _breakdown(2048).bytes_moved < _breakdown(0).bytes_moved
    # 0 means "unset", which must behave exactly like the residual width.
    assert _breakdown(0).bytes_moved == _breakdown(4096).bytes_moved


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


def _launched_with(tmp_path: Path, server_args: str):
    """A run state whose baseline anchor launched with ``server_args``."""
    return _state(tmp_path, {"envs": {"EXTRA_SGLANG_ARGS": server_args}})


def test_uniform_moe_runtime_quantization_reaches_perfmodel(tmp_path):
    meta = _load_small_moe_meta(tmp_path)
    state = _launched_with(tmp_path, "--quantization fp8 --dtype bfloat16")
    rt = rc.resolve_runtime_dtype(state, meta)
    applied = rc.apply_runtime_dtype(meta, rt)
    breakdown = _perfmodel(applied, concurrency=1, precision_tag=rt.compute_precision_tag)
    ops = {op.name: op for op in breakdown.ops}

    # Two layers, one routed expert: fp8 weight reads plus bf16 activation IO.
    assert ops["moe_fused"].bytes_moved == 2 * (3 * 16 * 8 + 2 * 16 * 2)
    assert ops["q_proj"].bytes_moved == 2 * (16 * 16 + 2 * 16 * 2)
    assert (meta.expert_weight_dtype_bytes, applied.expert_weight_dtype_bytes) == (2.0, 1.0)
    assert meta.expert_weight_bytes == 6144
    assert applied.weight_dtype_bytes == 1.0
    assert (applied.weight_bytes, applied.active_weight_bytes, applied.expert_weight_bytes) == (8192, 5888, 3072)
    assert rc.apply_runtime_dtype(applied, rt) == applied
    assert (meta.weight_bytes, meta.active_weight_bytes, meta.expert_weight_bytes) == (16384, 11776, 6144)


# ---- state-level entry points ----


def _state(tmp_path: Path, benchmark: dict, **attrs):
    """A run state whose baseline provenance points at a materialized yaml."""
    import yaml

    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / "baseline.yaml"
    cfg.write_text(yaml.safe_dump({"benchmark": benchmark}), encoding="utf-8")
    from types import SimpleNamespace

    base = dict(
        baseline_config_path=str(cfg),
        gpu_type="mi325x",
        model_path="",
        precision="",
        framework="",
        tp=0,
        conc=0,
        isl=0,
        osl=0,
        current_best={},
        optimization_stack=[],
    )
    base.update(attrs)
    return SimpleNamespace(**base)


def _serving_benchmark(model_dir: Path, **envs) -> dict:
    base = {"TP": "1", "CONC": "8", "ISL": "128", "OSL": "64"}
    base.update({k: str(v) for k, v in envs.items()})
    return {
        "model": str(model_dir),
        "framework": "sglang",
        "envs": base,
    }


def test_runtime_workload_prefers_the_benchmark_envs_over_state(tmp_path):
    """The yaml is the geometry of record; state attrs only fill its gaps."""
    st = _state(tmp_path, _serving_benchmark(tmp_path / "m"), tp=8, conc=99, isl=1, osl=2)
    rt = rc.resolve_runtime_workload(st)
    assert (rt.tp, rt.concurrency, rt.isl, rt.osl) == (1, 8, 128, 64)
    assert rt.gpu_type == "mi325x"
    assert rt.framework == "sglang"


def test_breakdown_from_state_reports_the_decode_ceiling(tmp_path, monkeypatch):
    publish_card(monkeypatch, MI325X_CARD)
    model = _write_model(tmp_path / "m", _DENSE_CFG, weight_bytes=8 * 1024**2)
    bd = rc.compute_roofline_breakdown_from_state(_state(tmp_path, _serving_benchmark(model)))

    assert bd.peak_tok_per_sec > 0
    assert bd.bound_kind in {"compute", "memory"}
    # The roofline takes the slower side, so the peak is the lower projection.
    assert bd.peak_tok_per_sec == pytest.approx(min(bd.mem_tok_per_sec, bd.cmp_tok_per_sec))


@pytest.mark.parametrize("mem, cmp", [(0.0, 250.0), (100.0, 0.0), (0.0, 0.0)])
def test_select_peak_and_bound_ignores_a_projection_it_could_not_compute(mem, cmp):
    """A zero is 'unknown', not 'infinitely slow'; it must not win the min."""
    peak, _kind = rc.select_peak_and_bound(mem, cmp)
    assert peak == max(mem, cmp)


def test_resolve_runtime_dtype_priority_and_ignores_workload_precision(tmp_path):
    """Recognized --quantization wins; unrecognized quant falls through; precision tags do not."""
    meta_fp32 = _dense_meta(weight_dtype_bytes=4.0)
    meta_fp8 = _dense_meta(weight_dtype_bytes=1.0)

    (tmp_path / "quant").mkdir()
    (tmp_path / "prequant").mkdir()
    (tmp_path / "dtype").mkdir()
    (tmp_path / "quant_vs_prequant").mkdir()
    (tmp_path / "prequant_vs_dtype").mkdir()
    (tmp_path / "fallback").mkdir()
    (tmp_path / "meta_eq_2").mkdir()
    (tmp_path / "meta_eq_0").mkdir()
    (tmp_path / "act_floor").mkdir()

    quant_state = _state(
        tmp_path / "quant",
        _serving_benchmark(tmp_path / "m", EXTRA_SGLANG_ARGS="--quantization fp8 --dtype bfloat16"),
        precision="fp4",
    )
    quant = rc.resolve_runtime_dtype(quant_state, meta_fp32)
    assert quant.source == "server_args_quantization"
    assert quant.quantization == "fp8"
    assert quant.weight_dtype_bytes == 1.0
    assert quant.activation_dtype_bytes == 2.0
    assert quant.compute_precision_tag == "fp8"

    prequant_state = _state(
        tmp_path / "prequant",
        _serving_benchmark(tmp_path / "m", EXTRA_SGLANG_ARGS="--quantization not-a-method"),
        precision="fp8",
    )
    prequant = rc.resolve_runtime_dtype(prequant_state, meta_fp8)
    assert prequant.source == "quantization_config"
    assert prequant.weight_dtype_bytes == 1.0
    assert prequant.compute_precision_tag == "fp8"

    dtype_state = _state(
        tmp_path / "dtype",
        _serving_benchmark(tmp_path / "m", EXTRA_SGLANG_ARGS="--dtype float32"),
        precision="fp8",
    )
    dtype = rc.resolve_runtime_dtype(dtype_state, meta_fp32)
    assert dtype.source == "server_args_dtype"
    assert dtype.quantization == "none"
    assert dtype.weight_dtype_bytes == 4.0
    assert dtype.activation_dtype_bytes == 4.0
    assert dtype.compute_precision_tag == "fp32"

    # 1-vs-2: server_args_quantization must beat quantization_config when both present.
    quant_vs_prequant_state = _state(
        tmp_path / "quant_vs_prequant",
        _serving_benchmark(tmp_path / "m", EXTRA_SGLANG_ARGS="--quantization fp8"),
        precision="fp4",
    )
    meta_fp4 = _dense_meta(weight_dtype_bytes=0.5)
    quant_vs_prequant = rc.resolve_runtime_dtype(quant_vs_prequant_state, meta_fp4)
    assert quant_vs_prequant.source == "server_args_quantization"
    assert quant_vs_prequant.weight_dtype_bytes == 1.0
    assert quant_vs_prequant.compute_precision_tag == "fp8"

    # 2-vs-3: quantization_config must beat server_args_dtype when both present.
    prequant_vs_dtype_state = _state(
        tmp_path / "prequant_vs_dtype",
        _serving_benchmark(tmp_path / "m", EXTRA_SGLANG_ARGS="--dtype float32"),
        precision="fp4",
    )
    prequant_vs_dtype = rc.resolve_runtime_dtype(prequant_vs_dtype_state, meta_fp8)
    assert prequant_vs_dtype.source == "quantization_config"
    assert prequant_vs_dtype.weight_dtype_bytes == 1.0
    assert prequant_vs_dtype.compute_precision_tag == "fp8"

    fallback_state = _state(tmp_path / "fallback", _serving_benchmark(tmp_path / "m"), precision="fp8")
    fallback = rc.resolve_runtime_dtype(fallback_state, meta_fp32)
    assert fallback.source == "config_torch_dtype"
    assert fallback.quantization == "none"
    assert fallback.weight_dtype_bytes == 2.0
    assert fallback.activation_dtype_bytes == 2.0
    assert fallback.compute_precision_tag == "bf16"

    # Upper edge of `0 < meta_w_bytes < 2.0`: 2.0 must fall through, not take quantization_config (which a `<= 2.0`
    # widening would incorrectly do).
    meta_eq_2 = rc.resolve_runtime_dtype(
        _state(tmp_path / "meta_eq_2", _serving_benchmark(tmp_path / "m")),
        _dense_meta(weight_dtype_bytes=2.0),
    )
    assert meta_eq_2.source == "config_torch_dtype"
    assert meta_eq_2.weight_dtype_bytes == 2.0

    # Lower edge: unknown (0.0) must not take quantization_config either.
    meta_eq_0 = rc.resolve_runtime_dtype(
        _state(tmp_path / "meta_eq_0", _serving_benchmark(tmp_path / "m")),
        _dense_meta(weight_dtype_bytes=0.0),
    )
    assert meta_eq_0.source == "config_torch_dtype"
    assert meta_eq_0.weight_dtype_bytes == 2.0

    # bf16 activation floor: --dtype fp8 is 1B, but activations stay >= 2.0.
    act_floor = rc.resolve_runtime_dtype(
        _state(
            tmp_path / "act_floor",
            _serving_benchmark(tmp_path / "m", EXTRA_SGLANG_ARGS="--dtype fp8"),
        ),
        meta_fp32,
    )
    assert act_floor.source == "server_args_dtype"
    assert act_floor.weight_dtype_bytes == 1.0
    assert act_floor.activation_dtype_bytes == 2.0


def test_compute_compute_bound_ceiling_fallback_and_degrade_to_zero(monkeypatch, tmp_path):
    # The measured peak (100.0) is far from the card's vendor peak (1307.4), so swapping the achievable-then-vendor
    # order would change the result.
    _plant_arch_json(monkeypatch, tmp_path / "measured", "MI325X", {"matrix_bf16": 100.0})
    target = rc.ComputeTarget(card=MI325X_CARD, platform="mi325x", num_gpus=2, precision_tag="bf16")

    active = 1_000_000_000
    weight = 9_000_000_000
    expected = (100.0 * 1e12 * 2) / (2.0 * active / 2.0)
    got = rc.compute_compute_bound_ceiling_tok_per_sec(
        target, active_weight_bytes=active, weight_bytes=weight, weight_dtype_bytes=2.0
    )
    assert got == pytest.approx(expected)

    # active→total-weight fallback (active_weight_bytes=0 falls back to weight_bytes).
    fallback = rc.compute_compute_bound_ceiling_tok_per_sec(
        target, active_weight_bytes=0, weight_bytes=weight, weight_dtype_bytes=2.0
    )
    assert fallback == pytest.approx((100.0 * 1e12 * 2) / (2.0 * weight / 2.0))
    assert fallback > 0.0

    # Vendor-peak fallback: a checkout with no arch JSON for the label leaves the card's peak.
    monkeypatch.setenv("TRACELENS_ROOT", str(tmp_path / "empty"))
    one_gpu = dataclasses.replace(target, num_gpus=1)
    vendor_fallback = rc.compute_compute_bound_ceiling_tok_per_sec(
        one_gpu, active_weight_bytes=active, weight_bytes=weight, weight_dtype_bytes=2.0
    )
    assert vendor_fallback == pytest.approx((1307.4 * 1e12) / (2.0 * active / 2.0))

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
