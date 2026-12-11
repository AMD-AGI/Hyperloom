# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A variant is measured against its reference only when both run the same benchmark harness."""

from __future__ import annotations

import pytest

from hyperloom.common.failure_signature import SERVE_FLAG
from hyperloom.launch.server_args import (
    HarnessFlagChangeError,
    harness_flag_change_reason,
    refuse_harness_flag_change,
)
from hyperloom.rounds.grid.grid_base import GridVariant
from hyperloom.orchestrator.actions.executors.grid._grid_variant_filter import ServingStack, apply_compatibility_filter

NO_PC = "--no-enable-prefix-caching"








@pytest.mark.parametrize(
    ("reference", "candidate", "differs"),
    [
        pytest.param("", "", False, id="both-empty"),
        pytest.param(None, NO_PC, True, id="candidate-only"),
        pytest.param(f"--max-num-seqs 64 {NO_PC}", "--max-num-seqs 64", True, id="reference-only"),
        pytest.param(f"{NO_PC} --max-num-seqs 64", f"--max-num-seqs 128 {NO_PC}", False, id="both-any-position"),
    ],
)
def test_a_harness_flag_exactly_one_launch_carries_is_refused_either_way(reference, candidate, differs):
    for ours, theirs in ((reference, candidate), (candidate, reference)):
        reason = harness_flag_change_reason(ours, theirs)
        assert (reason is not None) is differs
        if differs:
            assert NO_PC in reason
            with pytest.raises(HarnessFlagChangeError, match=NO_PC) as refused:
                refuse_harness_flag_change(ours, theirs)
            assert refused.value.error_class == SERVE_FLAG
        else:
            refuse_harness_flag_change(ours, theirs)


@pytest.mark.parametrize(
    ("reference", "candidate", "differs"),
    [
        pytest.param(NO_PC, f"{NO_PC} --enable-prefix-caching", True, id="candidate-re-enables-after-the-negative"),
        pytest.param("--enable-prefix-caching", f"--enable-prefix-caching {NO_PC}", True, id="candidate-disables-last"),
        pytest.param(NO_PC, f"--enable-prefix-caching {NO_PC}", False, id="negative-last-on-both"),
        pytest.param("", "--no_enable_prefix_caching", True, id="underscore-spelling"),
        pytest.param("", "--enable-prefix-caching", False, id="positive-is-the-default"),
    ],
)
def test_the_spelling_the_server_reads_last_decides_a_harness_flag(reference, candidate, differs):
    assert (harness_flag_change_reason(reference, candidate) is not None) is differs




def _vllm_recipe(tmp_path, operator_args: str):
    import yaml

    from hyperloom.rounds.grid.grid_runner import GridRecipe

    base_yaml = tmp_path / "base.yaml"
    base_yaml.write_text(
        yaml.safe_dump({"benchmark": {"framework": "vllm", "envs": {"EXTRA_VLLM_ARGS": operator_args}}}),
        encoding="utf-8",
    )
    return GridRecipe(base_yaml_path=base_yaml)


def test_the_launch_refuses_a_variant_that_adds_a_harness_flag(tmp_path):
    """The launch is the last point every path crosses, integrate_patch included, which skips the filter."""
    from hyperloom.rounds.grid.grid_runner import build_variant_yaml

    variant = GridVariant("patch_no_prefix_cache", f"--max-num-batched-tokens 16384 {NO_PC}")
    with pytest.raises(HarnessFlagChangeError, match=NO_PC) as refused:
        build_variant_yaml(_vllm_recipe(tmp_path, "--max-num-seqs 256"), variant, output_subdir=tmp_path / "v")
    assert refused.value.error_class == SERVE_FLAG


def test_the_launch_keeps_a_variant_inheriting_the_operators_harness_flag(tmp_path):
    import yaml

    from hyperloom.rounds.grid.grid_runner import build_variant_yaml

    variant = GridVariant("mnbt_16k", "--max-num-batched-tokens 16384")
    path = build_variant_yaml(
        _vllm_recipe(tmp_path, f"--max-num-seqs 256 {NO_PC}"), variant, output_subdir=tmp_path / "v"
    )
    assert NO_PC in yaml.safe_load(path.read_text(encoding="utf-8"))["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]


def test_an_agentx_candidate_adding_a_harness_flag_is_refused():
    from hyperloom.rounds.agentx_point import LaunchChanges, apply_launch_changes

    benchmark = {"agentx": {"enabled": True, "launch_overrides": {"version": 1, "append_args": ["--max-num-seqs=256"]}}}
    with pytest.raises(HarnessFlagChangeError, match=NO_PC):
        apply_launch_changes(benchmark, LaunchChanges(args=NO_PC))


def _agentx_launch_with_the_operators_flag() -> dict:
    return {
        "agentx": {"enabled": True, "launch_overrides": {"version": 1, "append_args": ["--max-num-seqs=256", NO_PC]}}
    }


def test_an_agentx_candidate_inheriting_the_accepted_harness_flag_is_launched():
    from hyperloom.rounds.agentx_point import LaunchChanges, apply_launch_changes

    benchmark = _agentx_launch_with_the_operators_flag()
    apply_launch_changes(benchmark, LaunchChanges(args="--max-num-batched-tokens 16384"))
    assert NO_PC in benchmark["agentx"]["launch_overrides"]["append_args"]


def test_an_agentx_candidate_removing_the_accepted_harness_flag_is_refused():
    from hyperloom.rounds.agentx_point import LaunchChanges, apply_launch_changes

    with pytest.raises(HarnessFlagChangeError, match=NO_PC):
        apply_launch_changes(_agentx_launch_with_the_operators_flag(), LaunchChanges(remove_args=[NO_PC]))


def test_the_launch_refuses_a_harness_flag_set_through_the_variants_env(tmp_path):
    from hyperloom.rounds.grid.grid_runner import build_variant_yaml

    variant = GridVariant("env_sets_carrier", "", extra_envs={"EXTRA_VLLM_ARGS": f"--max-num-seqs 256 {NO_PC}"})
    with pytest.raises(HarnessFlagChangeError, match=NO_PC):
        build_variant_yaml(_vllm_recipe(tmp_path, "--max-num-seqs 256"), variant, output_subdir=tmp_path / "v")










