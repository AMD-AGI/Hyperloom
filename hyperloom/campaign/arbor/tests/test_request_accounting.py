# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The critic's Check 3 weighs the measured window, not a total that includes the replay's warmup: the agentx bench
writes the window's own total and the warmup count, and the harness hands the critic its reading of them."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from arbor.policy import claude_loop
from arbor.state import CampaignState

ROOT = Path(__file__).resolve().parents[2]


def _converter(tmp_path: Path) -> Path:
    """The agentx bench's aggregate-to-bench_output converter, as a script of its own."""
    text = (ROOT / "packs" / "agentx" / "validator" / "bench_agentx.sh").read_text()
    body = re.search(r"python3 - \"\$AGG_JSON\" \"\$BENCH_OUTPUT\" <<'PYEOF'\n(.*?)\nPYEOF", text, re.S).group(1)
    path = tmp_path / "convert.py"
    path.write_text(body)
    return path


def _agg(accounting: dict | None) -> dict:
    agg = {
        "request_metrics": {"throughput": {"per_gpu": {"output_tput_tps": 10.0, "total_tput_tps": 900.0}}},
        "num_requests_successful": 149,
        "num_requests_total": 326,
    }
    if accounting is not None:
        agg["request_accounting"] = accounting
    return agg


def _convert(tmp_path: Path, agg: dict) -> dict:
    agg_path, out = tmp_path / "agg.json", tmp_path / "bench_output.json"
    agg_path.write_text(json.dumps(agg))
    subprocess.run(
        [sys.executable, str(_converter(tmp_path)), str(agg_path), str(out)], check=True, capture_output=True, text=True
    )
    return json.loads(out.read_text())


def test_the_agentx_bench_writes_the_window_total_and_the_warmup(tmp_path: Path) -> None:
    out = _convert(tmp_path, _agg({"records_profiled": 148, "records_error_dropped": 1, "records_warmup_dropped": 177}))
    assert out["num_requests_measured"] == 149 and out["num_requests_warmup"] == 177
    assert (out["num_requests_successful"], out["num_requests_total"]) == (149, 326), "the old keys as they were"
    plain = _convert(tmp_path, _agg(None))
    assert "num_requests_measured" not in plain and "num_requests_warmup" not in plain


def test_the_critic_reads_the_window_never_the_warmup_as_failures() -> None:
    text = claude_loop._request_accounting(
        {
            "num_requests_successful": 149,
            "num_requests_total": 326,
            "num_requests_measured": 149,
            "num_requests_warmup": 177,
        }
    )
    assert "149 of 149 requests in the measured window succeeded (0.0 % failed)" in text
    assert "177 warmup requests ran before the window: neither successes nor failures" in text
    by_warmup = claude_loop._request_accounting(
        {"num_requests_successful": 148, "num_requests_total": 326, "num_requests_warmup": 177}
    )
    assert "148 of 149 requests in the measured window succeeded (0.7 % failed)" in by_warmup
    neither = claude_loop._request_accounting({"num_requests_successful": 149, "num_requests_total": 326})
    assert "no total for the measured window" in neither and "same in every run is that warmup" in neither
    assert claude_loop._request_accounting({"status": "failed"}) == ""


def test_the_critic_prompt_carries_the_accounting_and_check_3_says_so() -> None:
    prompt = claude_loop._build_critic_prompt(
        CampaignState(),
        9,
        claude_loop._Shown(
            "diff",
            {
                "num_requests_successful": 149,
                "num_requests_total": 326,
                "num_requests_measured": 149,
                "num_requests_warmup": 177,
            },
            {"passed": True},
        ),
        claude_loop._Gated(True, "ok"),
    )
    assert "### Request accounting (the harness's reading, for Check 3)" in prompt
    assert "never count them as\nfailures" in prompt
