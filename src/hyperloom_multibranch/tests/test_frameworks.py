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


def test_a_sandbox_keeps_sglang_vllm_atom_and_xdit_read_only_and_each_is_a_known_component() -> None:
    assert read_only_components() == ("sglang", "vllm", "atom", "xdit")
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


@pytest.mark.parametrize(
    ("envs", "ranks"),
    [
        ({"EXTRA_XDIT_ARGS": "--use_cfg_parallel"}, 4),
        ({"EXTRA_XDIT_ARGS": "--use-cfg-parallel --ring_degree=2"}, 8),
        ({"EXTRA_XDIT_ARGS": "--ring-degree 2"}, 4),
        ({"XDIT_ULYSSES_DEGREE": "1"}, 1),
        ({"EXTRA_XDIT_ARGS": "--ulysses_degree 1 --ulysses_degree 4"}, 4),
        ({"EXTRA_XDIT_ARGS": "--nproc_per_node 8"}, 8),
    ],
)
def test_an_xdit_launch_on_more_or_fewer_ranks_than_its_cards_says_how_many(envs: dict[str, str], ranks: int) -> None:
    reason = framework_traits(Framework.XDIT).ranks_not_cards({"TP": "2", **envs})
    assert reason is not None and f"start {ranks} ranks" in reason and "2 cards" in reason


@pytest.mark.parametrize(
    "envs",
    [
        {},
        {"XDIT_ULYSSES_DEGREE": "1", "EXTRA_XDIT_ARGS": "--ring_degree 2"},
        {"EXTRA_XDIT_ARGS": "--ulysses_degree=1 --use_cfg_parallel --use_torch_compile"},
        {"EXTRA_XDIT_ARGS": "--nproc-per-node=2 --ulysses-degree 1 --ring_degree 2"},
        {"XDIT_ULYSSES_DEGREE": "1", "EXTRA_XDIT_ARGS": "--ring_degree 2 --ring_deg 2"},
    ],
)
def test_an_xdit_launch_on_as_many_ranks_as_its_cards_passes(envs: dict[str, str]) -> None:
    assert framework_traits(Framework.XDIT).ranks_not_cards({"TP": "2", **envs}) is None


@pytest.mark.parametrize(
    ("envs", "needed"),
    [
        ({"XDIT_ULYSSES_DEGREE": "1", "EXTRA_XDIT_ARGS": "--ring_degree 2 --ulysses_deg 2"}, 4),
        ({"XDIT_ULYSSES_DEGREE": "1", "EXTRA_XDIT_ARGS": "--ring_degree 2 --use-cfg"}, 4),
        ({"EXTRA_XDIT_ARGS": "--nproc_per_node 2 --ring_degree 2"}, 4),
    ],
)
def test_an_xdit_launch_whose_runner_needs_other_ranks_than_its_cli_starts_is_refused(
    envs: dict[str, str], needed: int
) -> None:
    reason = framework_traits(Framework.XDIT).ranks_not_cards({"TP": "2", **envs})
    assert reason is not None and f"runner would need {needed} ranks" in reason and "2 cards" in reason


def test_an_abbreviated_degree_the_cli_does_not_count_is_named() -> None:
    reason = framework_traits(Framework.XDIT).ranks_not_cards(
        {"TP": "2", "XDIT_ULYSSES_DEGREE": "2", "EXTRA_XDIT_ARGS": "--ring_deg 2"}
    )
    assert reason is not None and "runner would need 4 ranks" in reason and "abbreviated --ring_deg" in reason


def test_an_xdit_degree_that_is_no_number_is_refused_naming_it() -> None:
    reason = framework_traits(Framework.XDIT).ranks_not_cards({"TP": "2", "EXTRA_XDIT_ARGS": "--ring_degree two"})
    assert reason is not None and "cannot read its parallel degrees" in reason


@pytest.mark.parametrize("framework", [Framework.SGLANG, Framework.VLLM, Framework.ATOM, Framework.LLAMACPP])
def test_a_serving_framework_starts_as_many_ranks_as_its_cards_whatever_it_is_given(framework: str) -> None:
    assert framework_traits(framework).ranks_not_cards({"TP": "2", "EXTRA_VLLM_ARGS": "--use_cfg_parallel"}) is None
