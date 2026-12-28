# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Supplemental coverage for grid_runner pure helpers: the probe interpreter, the runtime benchmark overrides, and the
server flags a variant's YAML and the composed server arguments keep."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from hyperloom.launch.server_args import compose_server_args
from hyperloom.launch.tests._frozen_base import freeze_base
from hyperloom.rounds.grid import grid_runner as gr
from hyperloom.rounds import benchmark_interpreter as bi
from hyperloom.rounds.suite.rounds import TOOL_CACHE_ENV, session_route
from hyperloom.rounds.tests.test_suite_config import _base
from hyperloom.rounds.workload.benchmark_runtime import apply_runtime_benchmark_overrides
from hyperloom.rounds.workload.workload_envs import LaunchLayer


# -- resolve_probe_python / probe interpreter selection ------------------
@pytest.mark.parametrize(("image", "expected"), [(True, "/opt/venv/bin/python"), (False, "/usr/bin/python3")])
def test_resolve_probe_python_without_vllm_takes_the_images_interpreter_else_python3(
    monkeypatch, image, expected
) -> None:
    monkeypatch.delenv("VLLM_VENV_ROOT", raising=False)
    monkeypatch.setattr(bi.shutil, "which", lambda name, **_k: "/usr/bin/python3" if name == "python3" else None)
    monkeypatch.setattr(bi.Path, "is_file", lambda self: image and str(self) == "/opt/venv/bin/python")
    assert bi.resolve_probe_python("sglang") == expected


def test_a_vllm_sessions_rounds_run_under_the_vllm_venv_interpreter(monkeypatch, tmp_path) -> None:
    venv_python = tmp_path / "venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.touch(mode=0o755)
    monkeypatch.setenv("VLLM_VENV_ROOT", str(tmp_path / "venv"))
    monkeypatch.setenv(TOOL_CACHE_ENV, str(tmp_path / "tools"))
    session = tmp_path / "session"
    session.mkdir()
    freeze_base(session, _base("vllm"))
    assert session_route(session).framework_python == str(venv_python)


# -- apply_runtime_benchmark_overrides ------------------------------------
def test_runtime_overrides_model_and_gpu_no_framework_agent(monkeypatch) -> None:
    for k in ("TP", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(k, raising=False)
    bench: dict = {}
    apply_runtime_benchmark_overrides(
        bench,
        model_path="/models/x",
        gpu_type="mi355x",
    )
    assert bench["model"] == "/models/x"
    assert "runner_type" not in bench
    assert "benchmark_script" not in bench


def test_runtime_overrides_fill_the_rocr_mask_from_the_points_tp(monkeypatch) -> None:
    monkeypatch.setenv("TP", "8")
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    bench: dict = {"envs": {"TP": 2}}
    envs = apply_runtime_benchmark_overrides(bench)
    assert envs["TP"] == 2
    # TP>1 with no explicit ROCR -> auto-filled device list
    assert envs["ROCR_VISIBLE_DEVICES"] == "0,1"


# -- build_variant_yaml ---------------------------------------------------
def test_build_variant_yaml_dedupes_repeated_flags(tmp_path: Path) -> None:
    """When the base YAML and the base layer set the same flag, the materialized YAML must contain each flag only once
    (last wins).
    """
    base = tmp_path / "base.yaml"
    base.write_text(
        yaml.safe_dump(
            {
                "benchmark": {
                    "framework": "vllm",
                    "envs": {"EXTRA_VLLM_ARGS": "--attention-backend ROCM_ATTN"},
                },
            }
        ),
        encoding="utf-8",
    )
    out = gr.build_variant_yaml(
        gr.GridRecipe(base_yaml_path=base, base=LaunchLayer(extra_server_args="--attention-backend ROCM_AITER_FA")),
        gr.GridVariant("v1"),
        output_subdir=tmp_path / "v1",
    )
    cfg = yaml.safe_load(out.read_text(encoding="utf-8"))
    args = cfg["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    assert args.count("--attention-backend") == 1, f"duplicate flag: {args}"
    assert "ROCM_AITER_FA" in args, "last-wins should keep the base layer's value"


def test_build_variant_yaml_repeated_multi_value_flag_keeps_last(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text(
        yaml.safe_dump({"benchmark": {"framework": "sglang", "envs": {"EXTRA_SGLANG_ARGS": "--cuda-graph-bs 1 2 4"}}}),
        encoding="utf-8",
    )
    out = gr.build_variant_yaml(
        gr.GridRecipe(base_yaml_path=base, base=LaunchLayer(extra_server_args="--cuda-graph-bs 8 16")),
        gr.GridVariant("v1"),
        output_subdir=tmp_path / "v1",
    )
    assert yaml.safe_load(out.read_text(encoding="utf-8"))["benchmark"]["envs"]["EXTRA_SGLANG_ARGS"] == (
        "--cuda-graph-bs 8 16"
    )


def test_compose_server_args_replace_still_applies_remove_args() -> None:
    out = compose_server_args(
        inherited_args="--bad-base 1",
        base_extra_args="--also-bad 2",
        variant_extra_args="--bad-base 3 --keep 4",
        remove_args=["--bad-base"],
        args_mode="replace",
    )
    assert out == "--also-bad 2 --keep 4"


def test_compose_server_args_keeps_the_harness_flag_in_replace_mode() -> None:
    out = compose_server_args(
        inherited_args="--ignored",
        base_extra_args="--no-enable-prefix-caching --max-num-seqs 256",
        variant_extra_args="--kv-cache-dtype fp8",
        args_mode="replace",
    )
    assert out == "--no-enable-prefix-caching --max-num-seqs 256 --kv-cache-dtype fp8"
