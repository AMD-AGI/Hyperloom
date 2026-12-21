# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Tests for arbor.directions generate: a map from a host's root profile, the v2 pack as template.

The map MB splits among its Arbors is generated, from a dossier-only
pass or from "minimal directions from Hyperloom + the v2 pack as a template". This is the
second: no GPU time, the root profile MB already has.
"""

from __future__ import annotations

import json

from arbor import component
from arbor import directions as d
from arbor.directions import mapgen

# A large MoE model's root profile as MB writes it (root_profile), percent of GPU time per op.
PROFILE = {
    "source": "PRELUDE root profile",
    "commit": "0f16062b1234abcd",
    "job": "j1",
    "unit": "percent",
    "shares": {
        "aiter::fmoe_g1u1_a8w8": 22.0,
        "moe_align_block_size": 3.0,
        "topk_softmax": 1.0,
        "paged_attention_ll4mi": 18.0,
        "mla_decode_fwd": 6.0,
        "hipblaslt_gemm_bf16": 15.0,
        "aten::mm": 4.0,
        "cross_device_reduce_2stage": 9.0,
        "rccl_all_gather": 2.0,
        "fused_add_rmsnorm": 3.0,
        "rotary_embedding": 1.5,
        "silu_and_mul": 1.0,
        "sampler_greedy": 0.5,
        "hipMemcpyAsync": 4.0,
    },
}


def test_families_rank_by_share_with_their_amdahl_ceiling():
    dirs, summary = mapgen.generate(PROFILE)
    assert [x["id"] for x in dirs] == ["m-moe", "m-attn", "m-gemm", "m-comm", "m-fuse"]
    assert [x["rank"] for x in dirs] == [1, 2, 3, 4, 5]
    assert summary["groups"]["moe"] == 26.0 and summary["groups"]["attention"] == 24.0
    assert summary["groups"]["small"] == 5.5  # norm + rope + activation, one direction
    assert dirs[0]["ceiling"] == "<= 35% (Amdahl)"  # 100 * 26 / 74
    assert all(x["status"] == "open" and x["kind"] == "increment" for x in dirs)
    assert dirs[0]["title"] == mapgen.TEMPLATE["moe"][1]  # the template's framing
    assert dirs[0]["why"].startswith(
        "root profile (PRELUDE root profile, 0f16062b1234abcd): "
        "26.0 % of GPU time in 3 ops; largest aiter::fmoe_g1u1_a8w8 22.0 %"
    )
    # sampling is under the 2 % cut; a memcpy is no family, reported and not mapped
    assert "m-sampling" not in [x["id"] for x in dirs]
    assert summary["unmapped"] == [("hipMemcpyAsync", 4.0)]


def test_collectives_are_their_own_direction_not_attention_or_gemm():
    assert mapgen.family("cross_device_reduce_2stage") == "collectives"
    assert mapgen.family("rccl_all_gather") == "collectives"
    assert mapgen.family("aiter::fmoe_g1u1_a8w8") == "moe"
    assert mapgen.family("paged_attention_ll4mi") == "attention"
    assert mapgen.family("mla_decode_fwd") == "attention"  # MB's \bmla\b misses it
    assert mapgen.family("aten::mm") == "gemm" and mapgen.family("aten::mmx") is None
    assert mapgen.family("hipMemcpyAsync") is None


# The kernel shares of a CUDA-graph root profile (a dense model on vLLM), which MB
# gives when its profile has no op decomposition: kernel names, not ops.
KERNELS = {
    "source": "PRELUDE root profile's kernel shares",
    "unit": "percent",
    "shares": {
        "paged_attention_ll4mi_QKV_mfma4_kernel": 32.48,
        "Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs": 27.28,
        "aiter::add_rmsnorm_quant_kernel": 7.16,
        "Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs [Qwen3ForCausalLM]": 6.21,
        "hgemm_bf16_32x64x256x3_SPK1_W2x1x2_BLDS1_TN_AS1_0.kd": 6.08,
        "hgemm_bf16_32x64x128x4_SPK2_W1x1x4_BLDS1_TN_AS1_0.kd": 5.02,
        "at::native::elementwise_kernel_manual_unroll": 3.47,
        "triton_poi_fused_mul_silu_slice_0.kd": 2.12,
        "vllm::reshape_and_cache_kernel": 2.12,
        "Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU8_VW4.kd": 1.82,
        "paged_attention_ll4mi_reduce_kernel": 1.79,
        "_fwd_kernel.kd": 0.83,
        "aiter::bf16gemm_bf16_tn_256x256": 0.55,
        "__amd_rocclr_copyBuffer.kd": 0.22,
        "Memcpy HtoD": 0.01,
    },
}


def test_a_profile_of_kernel_names_maps_to_the_same_families():
    assert mapgen.family("Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU8_VW4.kd") == "gemm"
    assert mapgen.family("wvSplitK_hf_sml_") == "gemm"
    assert mapgen.family("vllm::reshape_and_cache_kernel") == "attention"
    assert mapgen.family("_fwd_kernel.kd") == "attention"
    assert mapgen.family("triton_fwd_kernel") is None  # only vLLM's own, at the start
    dirs, summary = mapgen.generate(KERNELS)
    assert [x["id"] for x in dirs] == ["m-gemm", "m-attn", "m-fuse"]
    assert round(summary["groups"]["gemm"], 2) == 46.96
    assert round(summary["groups"]["attention"], 2) == 37.22
    assert [op for op, _ in summary["unmapped"]] == ["__amd_rocclr_copyBuffer.kd", "Memcpy HtoD"]
    assert len(d.split(dirs, 2)) == 2


# The largest ops of an MB root profile (a dense FP8 model on SGLang):
# kernel names, each with the module that launched it, whose name may say "Attention" of a GEMM.
CALLERS = {
    "unit": "percent",
    "shares": {
        "paged_attention_ll4mi_QKV_mfma16_kernel": 30.74,
        "ck::kernel_gemm_xdl_cshuffle_v3_multi_d_blockscale_b_preshuffle [Qwen2MLP.MergedColumnParallelLinear]": 15.03,
        "ck::kernel_gemm_xdl_cshuffle_v3_multi_d_blockscale_b_preshuffle [Qwen3Attention.QKVParallelLinear]": 8.87,
        "ck::kernel_gemm_xdl_cshuffle_v3_multi_d_blockscale_b_preshuffle [Qwen3Attention.RowParallelLinear]": 8.34,
        "ck_tile::kentry [Qwen2MLP.MergedColumnParallelLinear]": 3.56,
        "aiter::add_rmsnorm_quant_kernel [Qwen3DecoderLayer.RMSNorm]": 3.21,
        "aiter::dynamic_per_group_scaled_quant_kernel [Qwen3Attention.QKVParallelLinear]": 1.49,
        "paged_attention_ll4mi_reduce_kernel": 1.86,
        "Memcpy DtoD": 0.40,
    },
}


def test_a_kernel_is_placed_by_its_own_name_before_the_module_that_launched_it():
    assert mapgen.family("ck::kernel_gemm_xdl_blockscale [Qwen3Attention.QKVParallelLinear]") == "gemm"
    assert mapgen.family("ck_tile::kentry [Qwen2MLP.RowParallelLinear]") == "gemm"  # by its module
    assert mapgen.family("aiter::add_rmsnorm_quant_kernel [Qwen3DecoderLayer.RMSNorm]") == "norm"
    assert mapgen.family("sglang::clamp_position_kernel") is None
    _, summary = mapgen.generate(CALLERS)
    assert round(summary["groups"]["attention"], 2) == 32.6  # 30.74 + 1.86, no GEMM
    assert round(summary["groups"]["gemm"], 2) == 37.29


def test_every_generated_direction_is_a_valid_plan_and_splits():
    dirs, _ = mapgen.generate(PROFILE)
    assert all(d._entry(x, listed=True)[1] is None for x in dirs)
    assert component.plan_entries({"component": {"plan": dirs}})[1] == []
    shares = d.split(dirs, 2)
    assert sorted(x["id"] for s in shares for x in s) == sorted(x["id"] for x in dirs)


def test_fractions_and_the_cut(tmp_path):
    frac = {"shares": {"attn_fwd": 0.6, "gemm_a8w8": 0.38, "rmsnorm": 0.02}}
    dirs, _ = mapgen.generate(frac)
    assert [x["id"] for x in dirs] == ["m-attn", "m-gemm", "m-fuse"]
    assert dirs[0]["why"].startswith("root profile (the host): 60.0 %")
    assert [x["id"] for x in mapgen.generate(frac, min_share=5)[0]] == ["m-attn", "m-gemm"]


def test_the_command_writes_the_map_or_exits_1(tmp_path, capsys):
    prof = tmp_path / "op_shares.json"
    prof.write_text(json.dumps(PROFILE))
    out = tmp_path / "plans" / "map.json"
    assert d.main(["generate", "--profile", str(prof), "--out", str(out)]) == 0
    written = json.loads(out.read_text())["directions"]
    assert [x["id"] for x in written] == ["m-moe", "m-attn", "m-gemm", "m-comm", "m-fuse"]
    assert "2. m-attn: 24.0 %, ceiling <= 32% (Amdahl)" in capsys.readouterr().out
    # The adapter's next step, as it runs it: split the generated map.
    assert d.main(["split", str(out), "--shares", "2", "--out", str(tmp_path / "shares")]) == 0
    assert (tmp_path / "shares" / "share-2.json").is_file()
    # Unusable profiles: no file, no shares, nothing above the cut. Nothing is written.
    for bad, why in ((tmp_path / "none.json", "No such file"), (tmp_path / "empty.json", "the profile has no shares")):
        if bad.name == "empty.json":
            bad.write_text('{"unit": "percent", "shares": {}}')
        gone = tmp_path / f"{bad.stem}-map.json"
        assert d.main(["generate", "--profile", str(bad), "--out", str(gone)]) == 1
        assert why in capsys.readouterr().err and not gone.exists()
    assert d.main(["generate", "--profile", str(prof), "--out", str(out), "--min-share", "50"]) == 1
    assert "no op family reaches 50 %" in capsys.readouterr().err
    assert d.main(["generate", "--out", str(out)]) == 2  # --profile missing: usage
