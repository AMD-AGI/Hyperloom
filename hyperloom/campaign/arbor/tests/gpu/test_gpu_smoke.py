# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The GPU smoke layer: on one GPU node, the real-device paths the CPU suite runs on stubs. A real server started,
served, read and stopped through the harness's own helpers, the ones a standalone campaign uses:

1. the server starts in the campaign's container, answers its health check and a one-token completion;
2. a short bench reading comes back through ``run_bench`` as a number;
3. the arm check reads the live process: its own flags pass, a flag it was not started with does not;
4. the cache endpoints the bench step uses answer;
5. the server holds its own card and no other (the masks, read by rocm-smi over every card);
6. the cache counter Arbor reads rises, and a used server is flushed, not restarted;
7. the pack's correctness check passes on the real model (when the config names one);
8. the stop leaves nothing serving, and the card's memory is given back.

test_gpu_server_ends.py runs first: a server that fails at its start.

Skipped unless ``ARBOR_GPU_SMOKE_CONFIG`` names a config (as test_turns_docker.py is without its image). The config is a
standalone one: ``docker_container`` a running container of the caller's own, with the model and the framework in it,
``gpu_ids`` one free card, ``bench_script`` this directory's bench_smoke.sh as the container sees it. On vLLM the
cache tests need ``"VLLM_SERVER_DEV_MODE": "1"`` in ``server_env`` (vLLM serves its cache flush only then): a node
where nobody else reaches the server's port. Bounded: each wait
has its own timeout; the layer takes a few minutes, most of it the server's boot.

Where there is no docker (a pod, which is the container), the layer runs on a component-mode config that serves on
this machine: ``"mode": "component"``, ``"docker_container": "@host"``, a ``session_root``. That is Arbor's other
serving path: the server is the harness's own process, stopped by its PID file's process group, and it gets no GPU
mask from Arbor (the host's hold). So ``gpu_ids`` must name the card it lands on, and test 5 then says nothing about
the masks; the standalone config on a docker node is what tests them, and ``docker exec`` itself.

What it does to the machine:

- Its first and last act is the standalone stop (``preflight.stop_server``): ``pkill -TERM -f`` for every framework's
  pattern inside that container, never SIGKILL. It stops nothing outside the container, and every server inside it, a
  campaign's too: name a container that serves nothing else.
- The card's memory is read with ``rocm-smi`` on the machine pytest runs on: run pytest on the GPU node. The last test
  asserts a reading for every card before it judges one.
- A pass means the card holds less than ``claude_loop.HELD_GB`` (10 GB) after the stop. It does not mean the node is
  as clean as a scheduler may want when the job exits (some drain a node for about 1 GiB held, or a GPU container
  left): check that, and remove the container, before the job ends. A pytest killed midway leaves the server up.

    ARBOR_GPU_SMOKE_CONFIG=smoke.json python3 -m pytest arbor/tests/gpu -m gpu -v -rs
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from arbor import component
from arbor.execute import bench, watch
from arbor.measure import armcheck
from arbor.policy import claude_loop

CONFIG = os.environ.get("ARBOR_GPU_SMOKE_CONFIG", "")
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not CONFIG, reason="ARBOR_GPU_SMOKE_CONFIG names no config")]

#: How long the server may take to boot (a 7B model from a network filesystem: about a minute).
BOOT_S = float(os.environ.get("ARBOR_GPU_SMOKE_BOOT_S", "900"))


@pytest.fixture(scope="module")
def config() -> dict:
    cfg = json.loads(Path(CONFIG).read_text())
    for key in ("docker_container", "model_path", "gpu_ids", "port", "bench_script"):
        assert cfg.get(key), f"the smoke's config needs {key}"
    return cfg


@pytest.fixture(scope="module")
def served(config):
    """One server for the module: started after a stop (nothing of the container's left serving), stopped at the end
    whatever the tests did."""
    container, cards = config["docker_container"], config["gpu_ids"]
    claude_loop._stop_server(config, container, cards)
    before = watch.gpu_vram_used(None)
    start = time.monotonic()
    pid = claude_loop._start_server(config)
    healthy = bool(pid) and claude_loop._wait_healthy(config, BOOT_S)
    said = {"pid": pid, "healthy": healthy, "boot_s": round(time.monotonic() - start, 1), "before": before}
    print(f"\n[gpu smoke] server pid {pid}, healthy {healthy} after {said['boot_s']} s")
    try:
        yield said
    finally:
        claude_loop._stop_server(config, container, cards)


def test_the_server_starts_and_answers(served, config):
    assert served["pid"] > 0, "the launch gave no PID"
    assert served["healthy"], f"no health in {BOOT_S} s"
    assert claude_loop._server_alive(config) is True
    assert claude_loop._one_token(config) == 200


def test_a_bench_reading_comes_back_as_a_number(served, config, tmp_path):
    out = bench.run_bench(config, tmp_path / "iter_1")
    print(f"[gpu smoke] bench: {out}")
    assert out.get("status") == "ok", out
    assert isinstance(out.get("output_throughput"), float) and out["output_throughput"] > 0
    assert out["num_requests_successful"] == int(config.get("num_prompts", 0))


def _arm(config: dict, where) -> dict:
    """The arm check as the loop takes it (``claude_loop._arm_check``): a server on ``@host`` is read by the PID file
    of its launch and its log in the session, one in a container by its process there. Without the PID file a
    server on ``@host`` reads "unknown: no container to read the server from"."""
    if component.server_on_host(config):
        pid_file, log = component.server_paths(component.session_root(config))
        return armcheck.check(config, where, pid_file=pid_file, server_log=log)
    return armcheck.check(config, where)


def test_the_arm_check_reads_the_live_process(served, config, tmp_path):
    ok = _arm(config, tmp_path / "ok")
    assert ok["status"] == "ok", ok
    assert (tmp_path / "ok" / "effective_config.json").exists()
    claimed = dict(config, server_flags=f"{config.get('server_flags', '')} --a-flag-it-was-not-started-with 1")
    lacking = _arm(claimed, tmp_path / "lacking")
    assert lacking["status"] == "mismatch" and lacking["missing_flags"] == ["--a-flag-it-was-not-started-with"]


def test_the_cache_endpoints_answer(served, config):
    assert claude_loop._flush_cache(config) is True
    tokens = claude_loop._served_prompt_tokens(config)
    if "--enable-metrics" in (config.get("server_flags") or ""):
        assert isinstance(tokens, float) and tokens > 0, "the bench's prompts are counted"


def test_the_server_holds_its_own_card_and_no_other(served, config):
    """The masks put the server on the config's card (ROCR_VISIBLE_DEVICES the card, HIP_VISIBLE_DEVICES 0): rocm-smi,
    which lists every card of the node, reads the memory there, and no other card gained any. Card 7 is not card 0,
    so a mask that is dropped or read twice moves the server, and this fails."""
    used = watch.gpu_vram_used(None)
    mine = watch._gpu_ids(config["gpu_ids"])
    assert served["before"] and sorted(used) == sorted(served["before"]), f"rocm-smi read other cards: {used}"
    assert all(used[card] >= claude_loop.HELD_GB for card in mine), f"the server's card holds no memory: {used}"
    gained = {card: gb - served["before"].get(card, 0) for card, gb in used.items() if card not in mine}
    assert all(gb < 1 for gb in gained.values()), f"another card gained memory: {gained}"


def test_the_cache_counter_rises_and_a_used_server_is_flushed_not_restarted(served, config):
    """The prompt-token counter Arbor reads to decide a cold cache (``_served_prompt_tokens``) is served under the name
    the framework module gives, and rises with each request; a server that has served is flushed by its endpoint,
    not restarted (a restart costs a whole boot each iteration)."""
    first = claude_loop._served_prompt_tokens(config)
    assert first is not None, "the counter Arbor reads is not on /metrics (--enable-metrics, or its name changed)"
    assert claude_loop._one_token(config) == 200
    assert claude_loop._served_prompt_tokens(config) > first
    mode, why = claude_loop._cold_cache(dict(config, bench_cache_fresh_tokens=1), config["docker_container"],
                                        config["gpu_ids"])
    assert mode == "flushed", (mode, why)
    assert claude_loop._one_token(config) == 200, "the server serves after the flush"


def test_the_pack_s_correctness_check_passes_on_the_real_model(served, config, tmp_path):
    """The pack's own check (``correctness_script``, e.g. packs/agentx/validator/correctness.sh) through
    ``run_correctness``, as a KEEP's check runs it: the real model answers, and the verdict is read back."""
    if not config.get("correctness_script"):
        pytest.skip("the config names no correctness_script")
    out = bench.run_correctness(config, tmp_path / "iter_1")
    print(f"[gpu smoke] correctness: {out}")
    assert out.get("passed") is True and out.get("score", 0) >= 2 / 3, out


def test_the_stop_leaves_nothing_serving_and_gives_the_card_back(served, config):
    claude_loop._stop_server(config, config["docker_container"], config["gpu_ids"])
    assert claude_loop._one_token(config) == 0, "nothing answers on the port"
    assert claude_loop._server_alive(config) is not True
    used = watch.gpu_vram_used(config["gpu_ids"])
    assert sorted(used) == sorted(watch._gpu_ids(config["gpu_ids"])), f"rocm-smi read not every card: {used}"
    held = {card: gb for card, gb in used.items() if gb >= claude_loop.HELD_GB}
    assert held == {}, f"the card still holds memory after the stop: {held}"
