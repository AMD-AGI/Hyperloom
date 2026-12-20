# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The GPU layer's extended tier: what a whole node shows and one card does not.

1. Two servers side by side, as two slots run them: one on cards 0-3, the other on cards 4-7, started apart, each in
   its own container. Both serve, each on its own cards; both bench at once; a stop of one leaves the other serving.
2. A stop during a bench: the server goes and the cards are given back within the stop's wait (SGLang keeps serving
   the bench before it exits, so a stop under load can take most of the bench's length), and the bench reads as
   failed or as a whole reading, never as a cut one.
3. A GSM8K subset through the pack's check: the campaign's size and floor reach it, and the model passes.

Skipped unless ``ARBOR_GPU_EXTENDED_CONFIG`` names a config: ``{"pair": [config, config], "apart_s": ..., "loaded":
config, "gsm8k": config}``, each config a standalone one as test_gpu_smoke.py's (its own running container, model and
cards; the gsm8k one's container has lm_eval). Bounded: each wait has its own timeout; the tier takes some tens of
minutes. Run pytest on the GPU node. Each stop is the container's whole sweep: name containers that serve nothing
else."""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from arbor.execute import bench, watch
from arbor.policy import claude_loop

CONFIG = os.environ.get("ARBOR_GPU_EXTENDED_CONFIG", "")
pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not CONFIG, reason="ARBOR_GPU_EXTENDED_CONFIG names no config")]

BOOT_S = float(os.environ.get("ARBOR_GPU_SMOKE_BOOT_S", "900"))


@pytest.fixture(scope="module")
def extended() -> dict:
    return json.loads(Path(CONFIG).read_text())


def _stop(config: dict) -> None:
    claude_loop._stop_server(config, config["docker_container"], config["gpu_ids"])


def _cards(config: dict) -> list[int]:
    return watch._gpu_ids(config["gpu_ids"])


def test_two_servers_side_by_side_serve_on_their_own_cards_and_stop_alone(extended, tmp_path):
    a, b = extended["pair"]
    assert not set(_cards(a)) & set(_cards(b)), "the pair's cards must not overlap"
    for c in (a, b):
        _stop(c)
    try:
        pid_a = claude_loop._start_server(a)
        time.sleep(float(extended.get("apart_s", 120)))
        pid_b = claude_loop._start_server(b)
        assert pid_a > 0 and pid_b > 0
        assert claude_loop._wait_healthy(a, BOOT_S), "the first server did not come up"
        assert claude_loop._wait_healthy(b, BOOT_S), "the second server, started next to the first, did not come up"

        used = watch.gpu_vram_used(None)
        print(f"\n[gpu extended] both serving: {used}")
        assert all(used[card] >= claude_loop.HELD_GB for card in _cards(a) + _cards(b)), used

        with ThreadPoolExecutor(2) as pool:          # both at once, as two slots bench
            outs = list(pool.map(lambda c: bench.run_bench(c, tmp_path / c["docker_container"] / "iter_1"), (a, b)))
        print(f"[gpu extended] benches: {outs}")
        assert all(o.get("status") == "ok" and o.get("output_throughput", 0) > 0 for o in outs), outs

        _stop(a)
        assert claude_loop._one_token(b) == 200, "the stop of the first server stopped the second"
        assert claude_loop._own_server_processes(a, a["docker_container"]) == []
        used = watch.gpu_vram_used(_cards(a))
        assert all(gb < claude_loop.HELD_GB for gb in used.values()), f"the first server's cards are held: {used}"
    finally:
        for c in (a, b):
            _stop(c)
    used = watch.gpu_vram_used(_cards(a) + _cards(b))
    assert all(gb < claude_loop.HELD_GB for gb in used.values()), f"cards held after both stops: {used}"


def test_a_stop_during_a_bench_frees_the_cards_within_its_wait(extended, tmp_path):
    config = extended["loaded"]
    _stop(config)
    out: dict = {}
    try:
        assert claude_loop._start_server(config) > 0
        assert claude_loop._wait_healthy(config, BOOT_S)
        bencher = threading.Thread(target=lambda: out.update(bench.run_bench(config, tmp_path / "iter_1")))
        bencher.start()
        time.sleep(float(extended.get("bench_before_stop_s", 30)))
        assert bencher.is_alive(), f"the bench ended before the stop: {out}"
        began = time.monotonic()
        _stop(config)
        held = claude_loop._lease_held_after_stop(config, config["docker_container"], config["gpu_ids"])
        took = time.monotonic() - began
        print(f"\n[gpu extended] stopped under load in {took:.0f} s; held {held!r}")
        assert held == "", f"the cards are held after the stop: {held}"
        assert claude_loop._own_server_processes(config, config["docker_container"]) == []
        bencher.join(timeout=float(config.get("bench_timeout", 600)) + 60)
        # SGLang serves what it has taken on before it exits on SIGTERM: the bench may finish whole. Whatever it ends
        # as, a reading must be a whole one, never one the stop cut short and still called ok.
        whole = out.get("num_requests_successful") == out.get("num_prompts") == int(config["num_prompts"])
        assert out and (out.get("status") != "ok" or whole), f"a bench cut by the stop read as a reading: {out}"
    finally:
        _stop(config)


def test_a_gsm8k_subset_runs_with_the_campaign_s_size_and_floor(extended, tmp_path):
    """The pack's GSM8K check (packs/serving/validator/correctness.sh, lm_eval 5-shot) through ``run_correctness``, as a
    KEEP's accuracy check runs it: the campaign's ``GSM8K_LIMIT`` and ``GSM8K_MIN`` reach the script (they are read
    from the static config, never the workspace), and the real model scores above the floor."""
    config = extended.get("gsm8k")
    if not config:
        pytest.skip("the config names no gsm8k server")
    _stop(config)
    try:
        assert claude_loop._start_server(config) > 0 and claude_loop._wait_healthy(config, BOOT_S)
        out = bench.run_correctness(config, tmp_path / "iter_1")
        print(f"\n[gpu extended] gsm8k: {out}")
        env = config["server_env"]
        assert out.get("gsm8k_limit") == int(env["GSM8K_LIMIT"]) and out.get("floor") == "model", out
        assert out.get("gsm8k_min") == float(env["GSM8K_MIN"]), out
        assert out.get("passed") is True and out.get("score", 0) >= float(env["GSM8K_MIN"]), out
    finally:
        _stop(config)
