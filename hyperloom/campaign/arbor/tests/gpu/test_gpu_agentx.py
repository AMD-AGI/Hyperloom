# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The agentx pack's own bench, end to end on a real server (E2).

An iteration's reading comes from the pack's ``bench_agentx.sh``: an InferenceX agentic trace replay (aiperf),
whose aggregate the script turns into ``bench_output.json``. The CPU suite runs it on a fake InferenceX checkout and a
fixture aggregate; here it runs for real and short (``DURATION``), through ``run_bench`` as an iteration's bench runs
it. The model must serve the traces' context, and ``AIPERF_MAX_CONTEXT_LENGTH`` must admit them: the smallest AgentX
trace needs 44,048 tokens, and with a cap below that the replay takes no trace and writes no results.

1. the server starts and answers;
2. the bench gives a whole reading: status ok, the per-GPU total throughput the script reads off the aggregate above
   0, and requests that succeeded.

Skipped unless ``ARBOR_GPU_AGENTX_CONFIG`` names a config: the smoke's keys, ``bench_script`` the pack's script as the
container sees it, and in ``server_env`` what the script asks of a campaign (``FRAMEWORK``, ``MODEL_PREFIX``,
``DURATION``..., and ``GPU_COUNT``, which InferenceX's aggregation needs), on a free card of a running container of the caller's own with an InferenceX checkout at
``INFMAX_CONTAINER_WORKSPACE``.

    ARBOR_GPU_AGENTX_CONFIG=agentx.json python3 -m pytest arbor/tests/gpu/test_gpu_agentx.py -m gpu -v -rs
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from arbor.execute import bench
from arbor.policy import claude_loop

CONFIG = os.environ.get("ARBOR_GPU_AGENTX_CONFIG", "")
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not CONFIG, reason="ARBOR_GPU_AGENTX_CONFIG names no config")]
BOOT_S = float(os.environ.get("ARBOR_GPU_SMOKE_BOOT_S", "900"))


def test_the_pack_s_agentx_bench_gives_a_whole_reading_through_run_bench(tmp_path):
    config = json.loads(Path(CONFIG).read_text())
    container, cards = config["docker_container"], config["gpu_ids"]
    claude_loop._stop_server(config, container, cards)
    try:
        start = time.monotonic()
        claude_loop._start_server(config)
        assert claude_loop._wait_healthy(config, BOOT_S), "the server did not come up"
        print(f"\n[gpu agentx] healthy after {time.monotonic() - start:.0f} s")
        began = time.monotonic()
        out = bench.run_bench(config, tmp_path / "iter_1")
        print(f"[gpu agentx] bench in {time.monotonic() - began:.0f} s: {json.dumps(out)[:1500]}")
        if out.get("status") != "ok":                 # the bench's own words, whole: what failed is in its middle
            print("[gpu agentx] the bench said:\n" + out.get("error", "")[-12000:])
        assert out.get("status") == "ok", out
        assert isinstance(out.get("total_throughput"), (int, float)) and out["total_throughput"] > 0, out
        assert out.get("num_requests_successful", 0) > 0, out
    finally:
        claude_loop._stop_server(config, container, cards)
