# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The AgentX workload file a session writes for its flags is validated before anything is written."""

from __future__ import annotations

import pytest
import yaml

from hyperloom.launch.agentx_benchmark import AgentXWorkload, validate_agentx_benchmark, write_agentx_benchmark


def test_explicit_workload_values_are_validated_before_writing(tmp_path):
    target = tmp_path / "benchmark.yaml"
    with pytest.raises(ValueError, match="positive envs.TP and envs.CONC"):
        write_agentx_benchmark(target, AgentXWorkload("sglang", "/model", "bf16", tp=1, ep=1, conc=0))
    assert not target.exists()


def test_the_written_file_is_a_workload_the_validation_accepts_with_the_model_directory_pinned(tmp_path):
    target = tmp_path / "benchmark.yaml"
    workload = AgentXWorkload("sglang", "org/model", "fp8", tp=2, ep=1, conc=8, model_path=str(tmp_path))

    write_agentx_benchmark(target, workload)

    benchmark = yaml.safe_load(target.read_text(encoding="utf-8"))["benchmark"]
    validate_agentx_benchmark(benchmark)
    assert benchmark["envs"] == {"TP": 2, "EP_SIZE": 1, "CONC": 8, "MODEL_PATH": str(tmp_path.resolve())}
