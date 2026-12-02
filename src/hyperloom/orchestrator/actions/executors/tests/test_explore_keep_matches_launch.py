# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An explore KEEP records the server args its round launched."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from hyperloom.inference_optimizer.grid_server_args import server_arg_groups
from hyperloom.orchestrator.actions.executors.agentx_point import LaunchChanges, apply_launch_changes
from hyperloom.orchestrator.actions.executors.explore import _ExploreRound
from hyperloom.orchestrator.actions.executors.grid._grid_runner import GridRecipe, GridVariant, _build_variant_yaml
from hyperloom.orchestrator.actions.executors.workload._workload_envs import LaunchLayer

_INHERITED_ARGS = "--tensor-parallel-size 1"
_BASELINE_VLLM = Path(__file__).parents[4] / "inference_optimizer" / "assets" / "configs" / "baseline_vllm.yaml"
_MTP2 = '--speculative-config {"method":"mtp","num_speculative_tokens":2}'
_MTP3 = '--speculative-config {"method":"mtp","num_speculative_tokens":3}'


def _baseline_config(tmp_path: Path) -> Path:
    cfg = yaml.safe_load(_BASELINE_VLLM.read_text(encoding="utf-8"))
    cfg["benchmark"].setdefault("envs", {})["EXTRA_VLLM_ARGS"] = _INHERITED_ARGS
    path = tmp_path / "baseline.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def _round(args: str, args_mode: str, remove_args: list[str]) -> _ExploreRound:
    rnd = _ExploreRound.__new__(_ExploreRound)
    rnd.inherited_args = _INHERITED_ARGS
    rnd.args = args
    rnd.args_mode = args_mode
    rnd.remove_args = remove_args
    return rnd


def _launched(tmp_path: Path, rnd: _ExploreRound, variant: GridVariant) -> str:
    recipe = GridRecipe(
        base_yaml_path=_baseline_config(tmp_path),
        base=LaunchLayer(extra_server_args=rnd.args, remove_args=list(rnd.remove_args), args_mode=rnd.args_mode),
    )
    path = _build_variant_yaml(recipe, variant, output_subdir=tmp_path / variant.name)
    return yaml.safe_load(path.read_text(encoding="utf-8"))["benchmark"]["envs"].get("EXTRA_VLLM_ARGS", "")


@pytest.mark.parametrize(
    ("stack_mode", "stack_remove"),
    [
        pytest.param("replace", [], id="on-a-replacing-stack"),
        pytest.param("append", [], id="on-an-appending-stack"),
    ],
)
def test_an_append_variant_that_removes_a_flag_and_sets_it_again_records_the_value_it_ran(
    tmp_path, stack_mode, stack_remove
):
    rnd = _round(f"--max-num-seqs 64 {_MTP2} --gpu-memory-utilization 0.9", stack_mode, stack_remove)
    variant = GridVariant(name="mtp_spec3", extra_server_args=_MTP3, remove_args=["--speculative-config"])

    recorded = rnd._next_effective_args(variant, rnd._run_remove_args(variant))

    assert server_arg_groups(recorded) == server_arg_groups(_launched(tmp_path, rnd, variant))
    assert '"num_speculative_tokens":3' in recorded
    assert '"num_speculative_tokens":2' not in recorded


def test_the_stack_a_keep_leaves_reads_as_the_next_round_launches_it(tmp_path):
    rnd = _round("--max-num-seqs 64 --gpu-memory-utilization 0.9", "replace", [])
    variant = GridVariant(name="seqs32", extra_server_args="--max-num-seqs 32", remove_args=["--max-num-seqs"])
    run_remove_args = rnd._run_remove_args(variant)
    rnd.args = rnd._next_effective_args(variant, run_remove_args)
    rnd.remove_args = list(run_remove_args)

    read = rnd._composed_args(rnd.args, rnd.remove_args)

    assert server_arg_groups(read) == server_arg_groups(_launched(tmp_path, rnd, GridVariant(name="next")))
    assert "--max-num-seqs 32" in read


def test_a_replace_variant_on_a_replacing_stack_still_drops_what_it_removes(tmp_path):
    rnd = _round(f"--max-num-seqs 64 {_MTP2}", "replace", [])
    variant = GridVariant(
        name="no_spec",
        extra_server_args="--max-num-seqs 32",
        remove_args=["--speculative-config"],
        args_mode="replace",
    )

    recorded = rnd._next_effective_args(variant, rnd._run_remove_args(variant))

    assert server_arg_groups(recorded) == server_arg_groups(_launched(tmp_path, rnd, variant))
    assert "--speculative-config" not in recorded


def _agentx_round(args: str) -> _ExploreRound:
    rnd = _round(args, "replace", [])
    rnd.point = SimpleNamespace(agentx=True)
    rnd.envs, rnd.unset_envs = {}, []
    rnd.grade_on_intvty = False
    rnd.round_id = "round-1"
    return rnd


def _keep_on(rnd: _ExploreRound, variant: GridVariant) -> None:
    row = {"fingerprint": variant.name, "provenance": "test", "gain_pct": 1.0, "graded_objective": "output"}
    rnd._keep(
        variant,
        variant,
        SimpleNamespace(workspace="", launch_evidence={}, launch_evidence_path=None),
        {**row, "gates": [], "tput": 0.0},
        {},
    )


def _agentx_launched(rnd: _ExploreRound, variant: GridVariant) -> str:
    benchmark: dict = {"agentx": {"enabled": True}}
    apply_launch_changes(
        benchmark, LaunchChanges(rnd.args, {}, list(rnd.remove_args), [], rnd.args_mode == "replace"), accepted=True
    )
    apply_launch_changes(
        benchmark,
        LaunchChanges(variant.extra_server_args, {}, variant.remove_args, [], variant.args_mode == "replace"),
    )
    return " ".join(benchmark["agentx"]["launch_overrides"]["append_args"])


def test_an_agentx_round_keeps_a_flag_a_keep_removed_and_set_again():
    rnd = _agentx_round("--max-num-seqs 64 --gpu-memory-utilization 0.9")
    _keep_on(rnd, GridVariant(name="seqs32", extra_server_args="--max-num-seqs 32", remove_args=["--max-num-seqs"]))
    variant = GridVariant(name="gmu95", extra_server_args="--gpu-memory-utilization 0.95")

    launched = _agentx_launched(rnd, variant)

    assert server_arg_groups(launched) == server_arg_groups(
        rnd._next_effective_args(variant, rnd._run_remove_args(variant))
    )
    assert "--max-num-seqs 32" in launched
    assert server_arg_groups(rnd._composed_args(rnd.args, rnd.remove_args)) == server_arg_groups(
        "--max-num-seqs 32 --gpu-memory-utilization 0.9"
    )
