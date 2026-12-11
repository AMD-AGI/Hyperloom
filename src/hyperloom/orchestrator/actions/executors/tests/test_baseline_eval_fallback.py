# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Baseline accuracy-eval handling: eval-rooted failure classification, enablement routing and the accuracy stop."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml


def _run(coro):
    return asyncio.run(coro)


# --- baseline accuracy missing -> stop the whole run -----------------------


def _stop_ctx(framework: str, recorder, params: dict | None = None) -> SimpleNamespace:
    task = SimpleNamespace(
        task_id="t-bl",
        kind="baseline",
        params={"framework": framework, **(params or {})},
    )
    return SimpleNamespace(task=task, extra={"shared_state": recorder})


def _dead_server_log(tmp_path, name="server.log"):
    """A round whose server booted, served the benchmark, then lost its engine."""
    p = tmp_path / name
    p.write_text(
        "INFO:     Application startup complete\n"
        "INFO 01:40:00 Avg generation throughput: 188.0 tokens/s\n"
        "ERROR 01:57:28 [serving.py:448] "
        "vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue.\n"
        "INFO:     Shutting down\n",
        encoding="utf-8",
    )
    return p


# --- the eval reader ---------------------------------------------------------
def _write_gsm8k_results(round_dir: Path, score: float) -> None:
    """Write a minimal lm-eval ``results*.json`` under a round dir."""
    d = round_dir / "benchmark_vllm_x"
    d.mkdir(parents=True, exist_ok=True)
    (d / "results_x.json").write_text(
        json.dumps({"results": {"gsm8k": {"exact_match,strict-match": score}}}),
        encoding="utf-8",
    )


def test_the_eval_reader_prefers_a_measured_rounds_file_over_a_warmups(tmp_path):
    attempt = tmp_path / "runs" / "baseline" / "786a793e"
    _write_gsm8k_results(attempt / "warmup_round", 0.10)
    _write_gsm8k_results(attempt / "measure_round", 0.90)

    from hyperloom.rounds.accuracy_gate import parse_eval_results

    parsed = parse_eval_results(attempt, framework="vllm")
    assert parsed["accuracy"] == pytest.approx(0.90)


# --- eval-origin enablement routing (flag on) ------------------------------


def _write_minimal_route_yaml(tmp_path: Path, framework: str = "sglang") -> Path:
    """Write a minimal materialized YAML for _route tests."""
    p = tmp_path / "route_config.yaml"
    cfg = {
        "benchmark": {
            "framework": framework,
            "model": "/path/models/test",
            "benchmark_script": f"{framework}_mi300x.sh",
            "precision": "bf16",
            "envs": {"CONC": 64, "ISL": 1024, "OSL": 1024, "TP": 8, "RUN_EVAL": "true"},
        }
    }
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return p


# --- the ruling reads the attempt's own result, never a results file outside it ---
def _attempt_beside_a_scored_one(tmp_path: Path) -> Path:
    """A single-round attempt's directory, next to an earlier attempt whose measured round scored 0.93."""
    runs_baseline = tmp_path / "runs" / "baseline"
    _write_gsm8k_results(runs_baseline / "786a793e" / "measure_round", 0.93)
    deciding = runs_baseline / "retry2_bootsafe"
    deciding.mkdir(parents=True)
    return deciding


def _measured_round_beside_a_scored_warmup(tmp_path: Path) -> Path:
    """A pair's measured round directory, next to a warm-up round directory that holds a 0.93 results file."""
    attempt = tmp_path / "runs" / "baseline" / "786a793e"
    _write_gsm8k_results(attempt / "warmup_round", 0.93)
    deciding = attempt / "measure_round"
    deciding.mkdir(parents=True)
    return deciding


_SCORED_OUTSIDE_THE_RESULT = pytest.mark.parametrize(
    "output_dir",
    [_attempt_beside_a_scored_one, _measured_round_beside_a_scored_warmup],
    ids=["by_another_attempt", "in_the_pairs_warmup_directory"],
)
