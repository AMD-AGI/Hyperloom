# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for router module."""

import pytest

from kernelforge.workflows.gemm_tune import router
from kernelforge.workflows.gemm_tune.model_analyzer import ModelProfile
from kernelforge.workflows.gemm_tune.router import RoutingEvidence, RoutingTarget, select_tuners


def _make_profile(is_moe=False, num_experts=0, **kwargs):
    defaults = {
        "model_path": "/fake/model",
        "hidden_size": 4096,
        "intermediate_size": 11008,
        "moe_intermediate_size": 0,
        "num_experts_per_tok": 0,
    }
    defaults.update(kwargs)
    return ModelProfile(is_moe=is_moe, num_experts=num_experts, **defaults)


class TestSelectTuners:
    def test_sglang_moe_bf16(self):
        profile = _make_profile(is_moe=True, num_experts=128, num_experts_per_tok=8, moe_intermediate_size=768)
        specs = select_tuners(profile, RoutingTarget(framework="sglang", precision="bf16", quant_type="none"))
        names = [s.name for s in specs if s.should_run]
        assert "fmoe_ck" in names
        assert "sglang_dense_bf16" in names

    def test_noncanonical_quant_types_resolve_to_a_dense_tuner(self):
        # Non-canonical quant_type spellings from callers must still select the right dense tuner instead of selecting
        # nothing (-> tuner_not_applicable). gpu_type is pinned so routing does not depend on the host's probed arch.
        profile = _make_profile(is_moe=False)
        for qt, expected in [
            ("w8a8_fp8", "a8w8"),
            ("a8w8_blockscale", "a8w8_blockscale"),
            ("a8w8_bpreshuffle", "a8w8_bpreshuffle"),
            (
                "a8w8_blockscale_bpreshuffle",
                "a8w8_blockscale_bpreshuffle",
            ),
        ]:
            specs = select_tuners(
                profile, RoutingTarget(framework="sglang", precision="fp8", quant_type=qt, gpu_type="mi300x")
            )
            names = [s.name for s in specs if s.should_run]
            assert expected in names, f"{qt} -> {names}"

    def test_bpreshuffle_skips_on_gfx950(self):
        # On gfx950 the CK a8w8_bpreshuffle tuner crashes (FNUZ/OCP dtype mismatch) and the blockscale+bpreshuffle
        # tuner writes a table the per-token serving op never reads, so tuning is skipped with a reason rather than
        # silently producing an unused config.
        profile = _make_profile(is_moe=False)
        specs = select_tuners(
            profile, RoutingTarget(framework="sglang", precision="fp8", quant_type="bpreshuffle", gpu_type="mi355x")
        )
        bpre = [s for s in specs if s.name == "a8w8_bpreshuffle"]
        assert bpre, [s.name for s in specs]
        assert not bpre[0].should_run
        assert "gfx950" in bpre[0].skip_reason
        # Must not silently fall back to the mismatched blockscale tuner.
        assert not any(s.name == "a8w8_blockscale_bpreshuffle" and s.should_run for s in specs)

    def test_sglang_dense_fp8_skips_when_no_shapes_obtainable(self):
        # Degenerate config (no dims) + no csv/shapes -> graceful skip, not a hard validation failure (M2).
        profile = _make_profile(is_moe=False, hidden_size=0, intermediate_size=0)
        specs = select_tuners(
            profile,
            RoutingTarget(
                framework="sglang",
                precision="fp8",
                quant_type="blockscale",
            ),
            RoutingEvidence(
                has_untuned_csv=False,
            ),
        )
        blockscale = [s for s in specs if s.name == "a8w8_blockscale"][0]
        assert not blockscale.should_run
        assert "GEMM shapes" in blockscale.skip_reason

    def test_unknown_framework(self):
        profile = _make_profile()
        specs = select_tuners(profile, RoutingTarget(framework="unknown", precision="bf16"))
        assert len(specs) == 0


class TestFp4UnsupportedArchSkip:
    """Automatic AITER FP4/MXFP4 routing skips known unsupported targets."""

    @pytest.mark.parametrize(
        ("gpu_type", "gfx_arch", "framework"),
        [
            ("mi300x", "gfx942", "sglang"),
            ("gfx1201", "gfx1201", "vllm-aiter"),
        ],
    )
    def test_moe_mxfp4_skipped_on_known_unsupported_arch(self, gpu_type, gfx_arch, framework):
        profile = _make_profile(is_moe=True, num_experts=128, num_experts_per_tok=8, moe_intermediate_size=768)
        specs = select_tuners(
            profile, RoutingTarget(framework=framework, precision="mxfp4", quant_type="mxfp4", gpu_type=gpu_type)
        )
        fmoe = [s for s in specs if s.name == "fmoe_ck"][0]
        assert not fmoe.should_run
        assert fmoe.skip_reason == f"AITER FP4/MXFP4 tuning unsupported on {gfx_arch}"


class TestGpuTypeAutoDetect:
    """gpu_type='auto'/'' probes the local host via rocminfo, then gates FP4."""

    def test_resolve_gfx_arch_auto_and_empty(self, monkeypatch):
        monkeypatch.setattr(router, "detect_arch", lambda: "gfx942")
        assert router._resolve_gfx_arch("auto") == "gfx942"
        assert router._resolve_gfx_arch("") == "gfx942"
        assert router._resolve_gfx_arch("  AUTO ") == "gfx942"
        # explicit values bypass detection
        assert router._resolve_gfx_arch("mi355x") == "gfx950"
        assert router._resolve_gfx_arch("gfx942") == "gfx942"


class TestOnlyTheMeasuredPrecisionIsTuned:
    """The vLLM Triton MoE sweep builds bf16 tensors and calls the unquantized fused_experts, and vLLM picks a tuned
    config by the dtype in its filename. A quantized MoE deployment could therefore only ever be handed tile sizes
    measured on weights it does not run, so the router must not order the sweep for one.
    """

    @staticmethod
    def _moe_profile(**kwargs):
        return _make_profile(is_moe=True, num_experts=128, num_experts_per_tok=8, moe_intermediate_size=1536, **kwargs)

    @staticmethod
    def _triton_spec(profile, **select_kwargs):
        specs = select_tuners(profile, RoutingTarget(framework="vllm", **select_kwargs))
        (spec,) = [s for s in specs if s.name == "vllm_moe_triton"]
        return spec

    @pytest.mark.parametrize(
        ("profile_kwargs", "select_kwargs", "named"),
        [
            ({}, {"precision": "fp8", "quant_type": "auto"}, "fp8"),
            ({}, {"precision": "fp8", "quant_type": "blockscale"}, "fp8"),
            # Hyperloom passes --quant-type auto for every model that is not fp8/fp4, so an AWQ or GPTQ checkpoint is
            # only visible in the quant method the router resolves out of the model config. Reading the raw argument
            # here would tune those models in bf16 and name the result after a precision nothing measured.
            ({"quant_method": "awq"}, {"precision": "bf16", "quant_type": "auto"}, "awq"),
            ({"quant_method": "gptq"}, {"precision": "bf16", "quant_type": "auto"}, "gptq"),
            ({}, {"precision": "bf16", "quant_type": "awq"}, "awq"),
            ({}, {"precision": "bf16", "quant_type": "gptq_marlin"}, "gptq"),
            # Hyperloom hands the router the runtime's own --quantization value, so an MXFP4 server arrives spelled
            # exactly like this; a w8a8-int8 checkpoint arrives as int8 with nothing in the quant type to show for it.
            ({}, {"precision": "mxfp4", "quant_type": "auto"}, "mxfp4"),
            ({}, {"precision": "fp4", "quant_type": "auto"}, "fp4"),
            ({}, {"precision": "int8", "quant_type": "auto"}, "int8"),
            ({"quant_method": "compressed-tensors"}, {"precision": "bf16", "quant_type": "auto"}, "compressed-tensors"),
            # An unstated precision is not a bf16 one: it leaves the quant type to say what the experts run.
            ({}, {"precision": "auto", "quant_type": "awq"}, "awq"),
            ({}, {"precision": "", "quant_type": "fp4"}, "fp4"),
        ],
    )
    def test_a_quantized_moe_is_not_ordered_a_bf16_sweep(self, profile_kwargs, select_kwargs, named):
        spec = self._triton_spec(self._moe_profile(**profile_kwargs), **select_kwargs)

        assert not spec.should_run
        assert named in spec.skip_reason

    def test_a_refused_sweep_advertises_no_runtime(self):
        # The 30 minutes it would have booked stays in the lane's budget for a tuner that can run.
        spec = self._triton_spec(self._moe_profile(quant_method="awq"), precision="bf16", quant_type="auto")

        assert spec.estimated_minutes == 0
