# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The framework registry: what a sandbox protects, and the weight-precision flags every framework's spellings add up
to."""

from __future__ import annotations

from pathlib import PurePosixPath

import pytest

from hyperloom.measure.compile import COMPONENT_LAYOUTS
from hyperloom_multibranch.frameworks import (
    FrameworkTraits,
    framework_traits,
    read_only_components,
    weight_precision_flags,
)
from inference_suite.frameworks import Framework

#: Every weight-precision setting the launch check reports, with each spelling a framework's parser reads as it.
SPELLINGS = {
    "--quantization": {"--quantization", "-q"},
    "--quantization-config": {"--quantization-config"},
    "--quantization-param-path": {"--quantization-param-path"},
    "--online-quant-config": {"--online_quant_config"},
    "--dtype": {"--dtype"},
    "the checkpoint": {"--model", "--model-path"},
    "the checkpoint's revision": {"--revision"},
    "--config": {"--config"},
    "--modelopt-quant": {"--modelopt-quant"},
    "--torchao-config": {"--torchao-config"},
    "--quantize-and-serve": {"--quantize-and-serve"},
    "--hf-config-path": {"--hf-config-path"},
    "--decrypted-config-file": {"--decrypted-config-file"},
    "--modelopt-checkpoint-restore-path": {"--modelopt-checkpoint-restore-path"},
    "--modelopt-checkpoint-save-path": {"--modelopt-checkpoint-save-path"},
    "--modelopt-export-path": {"--modelopt-export-path"},
    "--load-format": {"--load-format"},
    "--model-loader-extra-config": {"--model-loader-extra-config"},
    "--use_fp8_gemms": {"--use_fp8_gemms"},
    "--use_fp4_gemms": {"--use_fp4_gemms"},
    "--use_fp6_gemms": {"--use_fp6_gemms"},
    "--use_int8_gemms": {"--use_int8_gemms"},
    "--gemm_quantization": {"--gemm_quantization"},
    "--use_fp8_t5_encoder": {"--use_fp8_t5_encoder"},
    "--use_fp8_text_encoder": {"--use_fp8_text_encoder"},
    "--vae_dtype": {"--vae_dtype"},
}


def test_a_sandbox_keeps_sglang_vllm_and_xdit_read_only_and_each_is_a_known_component() -> None:
    assert read_only_components() == ("sglang", "vllm", "xdit")
    assert set(read_only_components()) <= set(COMPONENT_LAYOUTS)


@pytest.mark.parametrize("setting", sorted(SPELLINGS))
def test_the_frameworks_spell_every_weight_precision_setting_the_launch_check_reports(setting: str) -> None:
    flags = weight_precision_flags()
    assert set(flags) == set(SPELLINGS)
    assert set(flags[setting]) == SPELLINGS[setting]
    assert len(flags[setting]) == len(SPELLINGS[setting]), "each spelling once"


@pytest.mark.parametrize("framework", [Framework.LLAMACPP, Framework.CUSTOM, "tensorrt-llm"])
def test_a_framework_with_no_module_gets_the_defaults(framework: str) -> None:
    traits = framework_traits(framework)
    assert type(traits) is FrameworkTraits
    assert (traits.read_only_components, traits.inferencex_script_infix, traits.image_component) == ((), "", None)
    assert dict(traits.sandbox_env(PurePosixPath("/tmp"))) == {}
