# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A per-GPU metric booked as the server's total is not measured (arbor/policy/claude_loop/, ``_per_gpu_mismatch``).

The shape is an AgentX client's report: ``num_gpus`` at its top and ``request_metrics.throughput.per_gpu``."""

from __future__ import annotations

import json
from pathlib import Path

from arbor.policy import claude_loop

UNIT = {"metric": "total_token_throughput", "unit": "tok/s/GPU"}
KEY = "total_token_throughput"


def _report(iter_dir: Path, num_gpus: int = 4, per_gpu: float = 1000.46) -> None:
    client = iter_dir / "host_bench" / "client"
    client.mkdir(parents=True)
    (client / "inferencex_result.json").write_text(
        json.dumps(
            {
                "num_gpus": num_gpus,
                "tp": num_gpus,
                "request_metrics": {
                    "throughput": {
                        "per_gpu": {
                            "total_tput_tps": per_gpu,
                            "output_tput_tps": 10.0,
                            "input_tput_tps": per_gpu - 10.0,
                        }
                    }
                },
            }
        )
    )
    (iter_dir / "bench_output.json").write_text("{}")


def test_the_server_total_booked_as_per_gpu_is_refused(tmp_path: Path) -> None:
    _report(tmp_path)
    why = claude_loop._per_gpu_mismatch(UNIT, KEY, {KEY: 4000.0}, tmp_path)
    assert why and "is the server's total, not per GPU" in why and "4 GPUs" in why and "1000.5" in why, why


def test_a_per_gpu_value_a_unit_not_per_gpu_or_one_gpu_is_left_alone(tmp_path: Path) -> None:
    _report(tmp_path)
    assert claude_loop._per_gpu_mismatch(UNIT, KEY, {KEY: 997.0}, tmp_path) is None, "booked per GPU"
    assert claude_loop._per_gpu_mismatch({"unit": "tok/s"}, KEY, {KEY: 4000.0}, tmp_path) is None, "total asked"
    one = tmp_path / "one"
    _report(one, num_gpus=1, per_gpu=4000.0)
    assert claude_loop._per_gpu_mismatch(UNIT, KEY, {KEY: 4000.0}, one) is None, "a one-GPU report cannot tell"
    assert claude_loop._per_gpu_mismatch(UNIT, KEY, {KEY: 4000.0}, tmp_path / "none") is None, "no report"
    assert claude_loop._per_gpu_mismatch(UNIT, KEY, {KEY: "n/a"}, tmp_path) is None
