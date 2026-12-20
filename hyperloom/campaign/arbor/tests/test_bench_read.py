# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""component.bench_read: the host client's metrics read by path, by the harness, not by the bench agent."""

from __future__ import annotations

import json
import re
import subprocess

from arbor import component
from arbor.policy import claude_loop

READ = {"file": "report.json",
        "keys": {"e2e_norm_intvty_p50": "agentx.e2e_norm_intvty.p50",
                 "e2e_norm_intvty_p90": "agentx.e2e_norm_intvty.p90",
                 "output_throughput": "agentx.throughput.output_tokens_per_second"}}
CMD = "python -m inference_suite run --port {port} --out {out}"


def _config(**block):
    return {"mode": "component", "component": {"host": "hyperloom-mb", "bench_command": CMD, **block}}


def test_the_key_is_checked_and_needs_the_bench_command():
    assert component.bench_read_errors(READ, CMD) == []
    assert component.bench_read(_config(bench_read=READ)) == {**READ, "require": {}}
    assert component.bench_read({"component": {"bench_read": READ}}) is None            # not in component mode
    errors = component.bench_read_errors({"file": "../x.json", "keys": {}, "extra": 1}, None)
    assert len(errors) == 4 and "needs component.bench_command" in errors[0]
    assert "bench_read" in component.BLOCK_KEYS


def _run_block(text: str, tmp_path) -> None:
    for block in re.findall(r"   python3 - <<'READ'\n.*?\nREAD\n", text, re.S):
        subprocess.run(["bash", "-c", block], cwd=tmp_path, check=True, capture_output=True, text=True)


def test_the_harness_reads_the_report_and_a_missing_path_is_not_measured(tmp_path):
    out = tmp_path / "iter_3" / "host_bench"
    text = claude_loop._host_bench_steps(
        CMD, claude_loop._BenchPlace(8000, tmp_path / "iter_3", str(tmp_path / "bench.json")),
        claude_loop._BenchMetric("e2e_norm_intvty_p50", 1), claude_loop._HostRun(read=READ))
    assert "inference_suite run --port 8000" in text and "do not read the numbers yourself" in text
    report = {"agentx": {"e2e_norm_intvty": {"p50": 31.5, "p90": 22.0},
                         "throughput": {"output_tokens_per_second": 2100.0}}}
    (out / "report.json").write_text(json.dumps(report))
    _run_block(text, tmp_path)
    assert json.loads((tmp_path / "bench.json").read_text()) == {
        "status": "ok", "source": "bench_command", "e2e_norm_intvty_p50": 31.5, "e2e_norm_intvty_p90": 22.0,
        "output_throughput": 2100.0}
    del report["agentx"]["e2e_norm_intvty"]["p90"]                     # a guard the map names, missing
    (out / "report.json").write_text(json.dumps(report))
    _run_block(text, tmp_path)
    failed = json.loads((tmp_path / "bench.json").read_text())
    assert failed["status"] == "failed" and "agentx.e2e_norm_intvty.p90 is not a number" in failed["error"]
    (out / "report.json").unlink()
    _run_block(text, tmp_path)
    assert "did not read" in json.loads((tmp_path / "bench.json").read_text())["error"]


def test_no_path_for_the_objective_is_not_measured_and_replays_average_every_key(tmp_path):
    text = claude_loop._host_bench_steps(CMD, claude_loop._BenchPlace(8000, tmp_path / "i", str(tmp_path / "b.json")),
                                         claude_loop._BenchMetric("total_token_throughput", 1),
                                         claude_loop._HostRun(read=READ))
    (tmp_path / "i" / "host_bench" / "report.json").write_text("{}")
    _run_block(text, tmp_path)
    assert "no path for total_token_throughput" in json.loads((tmp_path / "b.json").read_text())["error"]
    two = claude_loop._host_bench_steps(CMD, claude_loop._BenchPlace(8000, tmp_path / "j", str(tmp_path / "c.json")),
                                        claude_loop._BenchMetric("e2e_norm_intvty_p50", 2),
                                        claude_loop._HostRun(read=READ))
    assert two.count("<<'READ'") == 2 and "c.json.run2" in two and "'output_throughput'" in two


def test_a_round_the_client_did_not_complete_is_not_measured(tmp_path):
    """The report keeps its numbers when the round stopped at the failed-request threshold; require makes that
    replay NOT_MEASURED, naming the path and what it found."""
    read = {**READ, "require": {"run_status": "completed", "agentx.stopped_by_threshold": False,
                                "agentx.fast_mode": False}}
    assert component.bench_read_errors(read, CMD) == []
    assert component.bench_read(_config(bench_read=read))["require"] == read["require"]
    assert "require must map dotted paths" in component.bench_read_errors({**READ, "require": {"x": [1]}}, CMD)[0]
    text = claude_loop._host_bench_steps(CMD, claude_loop._BenchPlace(8000, tmp_path / "i", str(tmp_path / "b.json")),
                                         claude_loop._BenchMetric("e2e_norm_intvty_p50", 1),
                                         claude_loop._HostRun(read=read))
    report = {"run_status": "completed",
              "agentx": {"stopped_by_threshold": False, "fast_mode": False,
                         "e2e_norm_intvty": {"p50": 31.5, "p90": 22.0},
                         "throughput": {"output_tokens_per_second": 2100.0}}}
    out = tmp_path / "i" / "host_bench" / "report.json"
    out.write_text(json.dumps(report))
    _run_block(text, tmp_path)
    assert json.loads((tmp_path / "b.json").read_text())["status"] == "ok"
    report["run_status"], report["agentx"]["stopped_by_threshold"] = "partial", True
    out.write_text(json.dumps(report))
    _run_block(text, tmp_path)
    error = json.loads((tmp_path / "b.json").read_text())["error"]
    assert 'run_status is "partial", not "completed"' in error and "agentx.stopped_by_threshold is true, not false" in error
    report["run_status"], report["agentx"]["stopped_by_threshold"] = "completed", 0     # a number is not false
    out.write_text(json.dumps(report))
    _run_block(text, tmp_path)
    assert "stopped_by_threshold is 0, not false" in json.loads((tmp_path / "b.json").read_text())["error"]
