# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The framework registry: what a sandbox protects, and the weight-precision flags every framework's spellings add up
to."""

from __future__ import annotations

import pytest

from hyperloom.measure.compile import COMPONENT_LAYOUTS
from hyperloom_multibranch.frameworks import read_only_components, weight_precision_flags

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
}


def test_a_sandbox_keeps_sglang_and_vllm_read_only_and_each_is_a_known_component() -> None:
    assert read_only_components() == ("sglang", "vllm")
    assert set(read_only_components()) <= set(COMPONENT_LAYOUTS)


@pytest.mark.parametrize("setting", sorted(SPELLINGS))
def test_the_frameworks_spell_every_weight_precision_setting_the_launch_check_reports(setting: str) -> None:
    flags = weight_precision_flags()
    assert set(flags) == set(SPELLINGS)
    assert set(flags[setting]) == SPELLINGS[setting]
    assert len(flags[setting]) == len(SPELLINGS[setting]), "each spelling once"
