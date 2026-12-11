# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""ExploreExecutor and explore_search ledger tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import yaml

from hyperloom.rounds.grid.grid_runner import GridRecipe, GridVariant
from hyperloom.rounds.grid.grid_base import _atom_default_grid

from hyperloom.rounds.workload.workload_envs import BenchmarkTarget, LaunchLayer


#: What the report mapper stamps on every AgentX round it accepts as evidence.
_AGENTX_EVIDENCE = {"valid_measurement": True, "diagnostic_only": False, "workload_identity": "agentx-workload"}


_CANDIDATE = "candidate"
# Names a flag the observed stack already holds at this value, so the argv half
# of the gate matches and the verdict turns on env alone.
_RESTATES_ARGV = "--max-running-requests 512"
# A knob a stack genuinely varies: the recipe reads it as
# ``${HICACHE_IO_BACKEND:-direct}``, so both values below are reachable.
_TUNED_ENV = "HICACHE_IO_BACKEND"
# The recipe's own env. The stack stamps it whether or not a variant names it,
# so it rides identically on both sides and the verdict turns on the delta.
_RECIPE_ENV = {"KV_OFFLOADING": "1"}
# The argv the base config carries before any variant overlays it.
_BASE_ARGS_ENV = {"EXTRA_SGLANG_ARGS": "--mem-fraction-static 0.9"}


def _stack_env(**changes: str) -> dict[str, str]:
    """The env the stack stamped: the recipe's, plus its own tuning."""
    return {**_RECIPE_ENV, **changes}


def _stack_config(**changes: object) -> dict[str, object]:
    """What the running engine resolved, typed as SGLang reports it."""
    return {"mem_fraction_static": 0.9, "max_running_requests": 512, **changes}


def _noop_filter_kwargs(tmp_path: Path, **overrides: object) -> dict:
    base_yaml = tmp_path / "base.yaml"
    base_yaml.write_text(
        yaml.safe_dump({"benchmark": {"framework": "sglang", "envs": {**_RECIPE_ENV, **_BASE_ARGS_ENV}}}),
        encoding="utf-8",
    )
    kwargs = {"base_yaml_path": base_yaml}
    kwargs.update(overrides)
    kwargs["recipe"] = GridRecipe(
        base_yaml_path=kwargs.pop("base_yaml_path"),
        base=LaunchLayer(extra_server_args="", extra_envs={}, remove_args=[], unset_envs=[], args_mode="append"),
        target=BenchmarkTarget(model_path=None, gpu_type=None, benchmark_script=None),
    )
    kwargs["observed"] = (
        kwargs.pop("observed_server_config", _stack_config()),
        kwargs.pop("observed_server_env", _stack_env()),
    )
    return kwargs


def _variant(args: str = _RESTATES_ARGV, **fields: object) -> GridVariant:
    return GridVariant(_CANDIDATE, extra_server_args=args, **fields)


# Each case is (id, variant, filter overrides). The verdict is the whole
# expectation: does the launch this variant would produce already match the
# stack the server is running?

# Everything the variant changes already holds in the running server, so the
# measurement would re-run the stack.
_ALREADY_THE_STACK = (
    (
        "same_argv_and_env",
        _variant(extra_envs={_TUNED_ENV: "kernel"}),
        {"observed_server_env": _stack_env(HICACHE_IO_BACKEND="kernel")},
    ),
    (
        # 3600 and 3600.0 are one value; the engine reports the float.
        "a_value_the_engine_reports_as_a_float",
        _variant("--watchdog-timeout 3600"),
        {"observed_server_config": _stack_config(watchdog_timeout=3600.0)},
    ),
)

# The variant changes something the stack does not hold, or the stack is not
# known to hold it: either way the variant runs.
_MUST_RUN = (
    ("different_argv_value", _variant("--max-running-requests 128"), {}),
    (
        "different_env_value",
        _variant(extra_envs={_TUNED_ENV: "direct"}),
        {"observed_server_env": _stack_env(HICACHE_IO_BACKEND="kernel")},
    ),
    (
        # chaojhou 1: parallelism is compared, not stripped.
        "different_parallelism_value",
        _variant("--dp-size 4"),
        {"observed_server_config": _stack_config(dp_size=8)},
    ),
    (
        # chaojhou 2: a list-valued flag is never judged against the merged config.
        "multi_value_flag_is_not_comparable",
        _variant("--cuda-graph-bs 1 2 4 8"),
        {"observed_server_config": _stack_config(cuda_graph_bs=[1, 2, 4, 8, 16])},
    ),
)


def _agentx_noop_filter_kwargs(tmp_path: Path) -> dict:
    workload = tmp_path / "agentx.yaml"
    workload.write_text(
        yaml.safe_dump(
            {
                "benchmark": {
                    "framework": "sglang",
                    "model": "Qwen/Qwen3-0.6B",
                    "agentx": {"enabled": True, "mode": "canonical"},
                    "envs": {"TP": "1", "EP_SIZE": "1", "CONC": "8"},
                }
            }
        ),
        encoding="utf-8",
    )
    kwargs = _noop_filter_kwargs(
        tmp_path, observed_server_config={"kv_cache_dtype": "fp8", "max_running_requests": 512}
    )
    kwargs["recipe"] = GridRecipe(
        base_yaml_path=workload,
        base=LaunchLayer(extra_server_args="--kv-cache-dtype fp8", extra_envs={"SGLANG_TEST": "1"}),
        target=BenchmarkTarget(model_path=None, gpu_type=None, benchmark_script=None),
    )
    return kwargs


# The operator baseline's own argv, as a vLLM stack carries it: both flags a
# restating variant names are already set here.
_VLLM_BASE_ARGV = "--kv-cache-dtype fp8 --enable-prefix-caching --max-num-seqs 64"


def _vllm_noop_filter_kwargs(tmp_path: Path) -> dict:
    base_yaml = tmp_path / "vllm_base.yaml"
    base_yaml.write_text(
        yaml.safe_dump(
            {
                "benchmark": {
                    "framework": "vllm",
                    "envs": {"VLLM_ROCM_USE_AITER": "1", "EXTRA_VLLM_ARGS": _VLLM_BASE_ARGV},
                }
            }
        ),
        encoding="utf-8",
    )
    return _noop_filter_kwargs(
        tmp_path,
        base_yaml_path=base_yaml,
        observed_server_config={"kv_cache_dtype": "fp8", "enable_prefix_caching": True, "max_num_seqs": 64},
        observed_server_env={"VLLM_ROCM_USE_AITER": "1"},
    )


def _vllm_baseline_state(tmp_path: Path, base_argv: str = _VLLM_BASE_ARGV, **envs: object) -> SimpleNamespace:
    config = tmp_path / "baseline.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "benchmark": {
                    "framework": "vllm",
                    "envs": {"VLLM_ROCM_USE_AITER": "1", **envs, "EXTRA_VLLM_ARGS": base_argv},
                }
            }
        ),
        encoding="utf-8",
    )
    return SimpleNamespace(baseline_config_path=str(config), current_best_measurement={})


def _round_update(round_no: int, fingerprint: str, name: str) -> dict:
    """One round's worth of executor ledger writes."""
    return {
        "tested": {fingerprint: {"name": name, "outcome": "REVERT"}},
        "last_round": {"round_id": f"explore-{round_no:03d}"},
    }


def _names(variants):
    return [v.name for v in variants]


def test_atom_default_grid_mla_moe_model_emits_all_gated_variants():
    """MoE + MLA + MTP-capable model class (``moe_mla``) unlocks the full atom seed grid (>= 5 variants)."""
    grid = _atom_default_grid(
        model_class="moe_mla",
        conc=64,
    )
    names = _names(grid)
    assert len(grid) >= 5, f"too few variants: {names}"
    assert "atom_level_2" in names
    assert "atom_level_3" not in names
    assert "atom_prefix_cache" in names
    assert "atom_ep" in names, "MoE branch missing for moe_mla"
    assert "atom_dp_attn" in names, "MLA branch missing for moe_mla"
    assert "atom_mtp_3" in names, "MTP branch missing for moe_mla"
    assert "atom_mtp_1" in names
    assert "atom_cudagraph_bracket" in names


def test_atom_default_grid_dense_model_omits_moe_mla_mtp():
    """Dense model class must NOT emit MoE / MLA / MTP variants (would fail flag-compat or crash atom)."""
    grid = _atom_default_grid(
        model_class="dense",
        conc=8,
    )
    names = _names(grid)
    assert "atom_ep" not in names
    assert "atom_dp_attn" not in names
    assert "atom_mtp_3" not in names
    assert "atom_mtp_1" not in names
    assert "atom_level_2" in names
    assert "atom_level_3" not in names
    assert "atom_prefix_cache" in names


def test_atom_default_grid_fp8_model_emits_kv_fp8():
    grid = _atom_default_grid(
        model_class="moe_fp8",
        conc=16,
    )
    names = _names(grid)
    assert "atom_kv_fp8" in names
    assert "atom_ep" in names


def test_atom_default_grid_non_fp8_omits_kv_fp8():
    grid = _atom_default_grid(model_class="dense", conc=8)
    names = _names(grid)
    assert "atom_kv_fp8" not in names


def test_atom_default_grid_variants_have_unique_names():
    """Names must be unique within each model class's grid (the ledger keys by name per round)."""
    for mc in ("dense", "moe", "moe_mla", "moe_mla_nsa", "moe_fp8", ""):
        grid = _atom_default_grid(model_class=mc, conc=32)
        names = _names(grid)
        assert len(names) == len(set(names)), f"duplicate names in atom grid for model_class={mc!r}: {names}"


def test_atom_default_grid_variants_carry_default_grid_provenance():
    grid = _atom_default_grid(model_class="moe_mla", conc=64)
    for v in grid:
        assert getattr(v, "provenance", None) == "default_grid", (
            f"variant {v.name!r} provenance not set to default_grid"
        )


def test_atom_default_grid_conc_zero_omits_cudagraph_bracket():
    """When CONC is unavailable, the bracket variant is skipped."""
    grid = _atom_default_grid(model_class="dense", conc=0)
    assert "atom_cudagraph_bracket" not in _names(grid)


def _write_atom_baseline_yaml(path: Path) -> None:
    """Atom-flavoured base YAML for gap-G1 cold-start wiring tests."""
    cfg = {
        "benchmark": {
            "framework": "atom",
            "model": "/path/models/Qwen-Qwen3-32B",
            "precision": "fp8",
            "run_mode": "local",
            "envs": {"TP": 4, "CONC": 64, "ISL": 1024, "OSL": 1024},
            "benchmark_script": "atom_mi355x.sh",
            "timeout_seconds": 600,
            "profiler": {
                "torch_profiler": {"enabled": False},
                "system_profiler": {"enabled": False},
            },
            "gpu_selection": {"auto": False},
        },
    }
    with path.open("w") as f:
        yaml.safe_dump(cfg, f)


_AITER_ON = {"VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_MOE": "1"}
_MOE_INIT_DEATH = (
    "(EngineCore_DP0 pid=7) ERROR ValueError: Unquantized MoE backend 'ROCm AITER' is unsupported\n"
    "(APIServer pid=1) RuntimeError: Engine core initialization failed. See root cause above."
)


_SIBLING = {"name": "v02_aiter_moe_plus_knob", "extra_envs": {**_AITER_ON, "HL_KNOB": "1"}}
