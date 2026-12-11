# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The AgentX workload file a session writes for its flags is validated before anything is written."""

from __future__ import annotations

import pytest

from hyperloom.launch.agentx_benchmark import AgentXWorkload, write_agentx_benchmark


def test_explicit_workload_values_are_validated_before_writing(tmp_path):
    target = tmp_path / "benchmark.yaml"
    with pytest.raises(ValueError, match="positive envs.TP and envs.CONC"):
        write_agentx_benchmark(target, AgentXWorkload("sglang", "/model", "bf16", tp=1, ep=1, conc=0))
    assert not target.exists()
