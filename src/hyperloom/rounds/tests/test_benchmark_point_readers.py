# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from hyperloom.common.benchmark_config import BenchmarkPointError
from hyperloom.rounds.accuracy_gate import materialized_run_eval_disabled
from hyperloom.rounds.workload.launch_evidence import RequestedLaunch, build_launch_evidence
from hyperloom.orchestrator.actions.executors.workload._launch_restatement import read_launch

_NO_BLOCK = {"other": {}}


def _point(tmp_path: Path, document: object) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def test_a_config_without_a_benchmark_block_keeps_the_eval_on(tmp_path: Path) -> None:
    assert materialized_run_eval_disabled(_point(tmp_path, _NO_BLOCK)) is False


def test_the_eval_switch_reads_the_point(tmp_path: Path) -> None:
    path = _point(tmp_path, {"benchmark": {"framework": "vllm", "model": "/m", "envs": {"RUN_EVAL": "0", "TP": 4}}})

    assert materialized_run_eval_disabled(path) is True


def test_launch_evidence_of_a_config_that_is_not_a_point_declares_nothing(tmp_path: Path) -> None:
    path = _point(tmp_path, _NO_BLOCK)

    evidence = build_launch_evidence(RequestedLaunch(path, "vllm"), actual_server_log=None, slot=tmp_path)

    assert (evidence["framework"], evidence["model_path"], evidence["requested_server_env"]) == ("vllm", "", {})
    assert evidence["materialized_config_path"] == str(path)




