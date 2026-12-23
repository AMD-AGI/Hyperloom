# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The agentx bench runs the replay with whichever client the InferenceX checkout holds: its older
benchmarks/benchmark_lib.sh, or its current `infx` package (python3 -m infx.bench agentic). Each is run here whole,
against a fake checkout whose client writes an aggregate, and the bench's own conversion is read."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "packs" / "agentx" / "validator" / "bench_agentx.sh"

AGGREGATE = {
    "conc": 8,
    "tp": 8,
    "ep": 1,
    "num_requests_successful": 40,
    "num_requests_total": 52,
    "request_metrics": {
        "throughput": {"per_gpu": {"output_tput_tps": 120.5, "total_tput_tps": 9000.0}},
        "latency": {
            "intvty": {"p90": 21.5, "p50": 30.0, "mean": 29.0},
            "tpot": {"p90": 0.046},
            "ttft": {"p90": 1.25},
            "e2e_norm_intvty": {"p50": 18.0, "p90": 11.0},
        },
    },
    "request_accounting": {"records_profiled": 40, "records_error_dropped": 2, "records_warmup_dropped": 10},
}

# A client of the current layout: `python3 -m infx.bench agentic`, which writes its aggregate where the bench asked.
INFX_MAIN = """import json, os, sys
assert sys.argv[1:] == ["agentic"], sys.argv
out = os.path.join(os.environ["AGENTIC_OUTPUT_DIR"], os.environ["RESULT_FILENAME"] + ".json")
agg = json.loads(os.environ["FAKE_AGGREGATE"])
agg["seen"] = {k: os.environ.get(k) for k in ("MODEL", "SERVED_MODEL_NAME", "CONC", "EVAL_ONLY",
                                              "KV_OFFLOAD_BACKEND_METADATA", "AIPERF_SERVER_METRICS_URLS")}
agg["seen"]["cwd"] = os.getcwd()
json.dump(agg, open(out, "w"))
"""

# A client of the older layout: the four functions the bench calls, the last of which writes the aggregate.
LIB = """install_agentic_deps() { :; }
resolve_trace_source() { :; }
build_replay_cmd() { REPLAY_CMD="replay --out $1"; }
run_agentic_replay_and_write_outputs() {
    printf '%s' "$FAKE_AGGREGATE" > "$AGENTIC_OUTPUT_DIR/$RESULT_FILENAME.json"
    printf '%s' "$REPLAY_CMD" > "$AGENTIC_OUTPUT_DIR/replay_cmd.txt"
}
"""


def _checkout(tmp_path: Path, lib: bool = False, infx: str | None = None) -> Path:
    """A fake InferenceX checkout: with the older library, with the `infx` package at ``infx`` (a subdirectory, or
    "" for its root), or with both."""
    home = tmp_path / "InferenceX"
    home.mkdir()
    if lib:
        (home / "benchmarks").mkdir()
        (home / "benchmarks" / "benchmark_lib.sh").write_text(LIB)
    if infx is not None:
        package = home / infx / "infx" / "bench"
        package.mkdir(parents=True)
        (package.parent / "__init__.py").write_text("")
        (package / "__init__.py").write_text("")
        (package / "__main__.py").write_text(INFX_MAIN)
    return home


def _run(tmp_path: Path, home: Path, **env) -> tuple[subprocess.CompletedProcess, Path]:
    out = tmp_path / "iter" / "bench_output.json"
    out.parent.mkdir(exist_ok=True)
    weights = tmp_path / "weights"
    weights.mkdir(exist_ok=True)
    full = {
        "PATH": os.environ["PATH"],
        "PORT": "8000",
        "MODEL_PATH": str(weights),
        "MODEL_NAME": "org/model",
        "CONCURRENCY": "8",
        "NUM_PROMPTS": "320",
        "BENCH_OUTPUT": str(out),
        "MODEL_PREFIX": "model",
        "FRAMEWORK": "vllm",
        "INFMAX_CONTAINER_WORKSPACE": str(home),
        "FAKE_AGGREGATE": json.dumps(AGGREGATE),
        **env,
    }
    return subprocess.run(["bash", str(BENCH)], env=full, capture_output=True, text=True, cwd=tmp_path), out


@pytest.mark.parametrize("where", ["", "inferencex-e2e"])
def test_a_checkout_of_the_current_layout_is_benched_through_the_infx_package(tmp_path, where):
    home = _checkout(tmp_path, infx=where)
    done, out = _run(tmp_path, home, KV_OFFLOAD_BACKEND="lmcache")
    assert done.returncode == 0, done.stderr
    assert "CLIENT=infx" in done.stdout
    result = json.loads(out.read_text())
    assert result["status"] == "ok" and result["output_throughput"] == 120.5 and result["total_throughput"] == 9000.0
    # The window's own total and the warmup, which the critic weighs, and the replay's latency figures.
    assert result["num_requests_measured"] == 42 and result["num_requests_warmup"] == 10
    assert result["p90_ttft_s"] == 1.25 and result["p90_tpot_s"] == 0.046 and result["e2e_norm_intvty_p50"] == 18.0
    # The decode-only interactivity is not written: a host's "P50 interactivity" is the end-to-end axis.
    assert "p50_interactivity" not in result and "p90_interactivity" not in result
    seen = json.loads(Path(result["agg_json_path"]).read_text())["seen"]
    # It ran in the package's own directory, with the tokenizer's source, and was not asked for an eval-only run.
    assert Path(seen["cwd"]) == home / where and seen["MODEL"] == str(tmp_path / "weights")
    assert seen["SERVED_MODEL_NAME"] == "org/model" and seen["CONC"] == "8" and seen["EVAL_ONLY"] == "false"
    assert json.loads(seen["KV_OFFLOAD_BACKEND_METADATA"]) == {"name": "lmcache"}
    assert seen["AIPERF_SERVER_METRICS_URLS"] == "http://localhost:8000/metrics"


def test_a_checkout_of_the_older_layout_is_benched_as_before(tmp_path):
    home = _checkout(tmp_path, lib=True)
    done, out = _run(tmp_path, home, FRAMEWORK="sglang")
    assert done.returncode == 0, done.stderr
    assert "CLIENT=lib" in done.stdout
    result = json.loads(out.read_text())
    assert result["output_throughput"] == 120.5 and result["num_requests_measured"] == 42
    # The library's own command, with the metrics endpoint an SGLang server needs.
    assert (out.parent / "replay_cmd.txt").read_text().endswith("--server-metrics http://localhost:8000/metrics")


def test_the_older_layout_is_taken_when_both_are_there_unless_the_config_names_the_other(tmp_path):
    home = _checkout(tmp_path, lib=True, infx="inferencex-e2e")
    done, _ = _run(tmp_path, home)
    assert done.returncode == 0 and "CLIENT=lib" in done.stdout
    done, _ = _run(tmp_path, home, AGENTX_CLIENT="infx")
    assert done.returncode == 0 and "CLIENT=infx" in done.stdout


def test_a_checkout_with_neither_client_says_so_and_writes_no_result(tmp_path):
    home = _checkout(tmp_path)
    done, out = _run(tmp_path, home)
    assert done.returncode == 1 and "neither benchmarks/benchmark_lib.sh nor the" in done.stderr
    assert not out.exists()
    done, _ = _run(tmp_path, home, AGENTX_CLIENT="infx")
    assert done.returncode == 1 and "has no infx/bench" in done.stderr
    other = tmp_path / "other"
    other.mkdir()
    done, _ = _run(tmp_path, _checkout(other, lib=True), AGENTX_CLIENT="aiperf")
    assert done.returncode == 1 and "it is lib or infx" in done.stderr


def test_an_aggregate_without_the_latency_block_adds_no_empty_figures(tmp_path):
    home = _checkout(tmp_path, infx="")
    plain = {**AGGREGATE, "request_metrics": {"throughput": AGGREGATE["request_metrics"]["throughput"]}}
    done, out = _run(tmp_path, home, FAKE_AGGREGATE=json.dumps(plain))
    assert done.returncode == 0, done.stderr
    result = json.loads(out.read_text())
    assert "p90_ttft_s" not in result and "e2e_norm_intvty_p50" not in result
