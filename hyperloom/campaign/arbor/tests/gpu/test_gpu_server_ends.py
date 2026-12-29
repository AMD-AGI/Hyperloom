# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The GPU layer: a server that fails at its start, on a real device. On CPU the death and the stop run on stubs; here
the real framework exits on a flag it does not know, in the campaign's container, on the config's card:

1. the harness sees it dead within a few polls, not after the boot cap;
2. the stop after it leaves no server process in the container and the card's memory given back.

Runs before test_gpu_smoke.py (file order), with no server of its own left: the stop is the container's whole sweep.
Same config and rules as test_gpu_smoke.py (``ARBOR_GPU_SMOKE_CONFIG``; run pytest on the GPU node)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from arbor.execute import watch, workspace
from arbor.policy import claude_loop

CONFIG = os.environ.get("ARBOR_GPU_SMOKE_CONFIG", "")
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not CONFIG, reason="ARBOR_GPU_SMOKE_CONFIG names no config")]

#: The wait the failed start is given: well above the few polls a dead server needs, well below a boot.
WAIT_S = 240
#: A dead server is seen within two polls of its death; the framework needs some seconds to reach the flag.
SEEN_S = 90


@pytest.fixture(scope="module")
def failed() -> dict:
    """One start that fails (a flag no framework has), waited for, then stopped; what was seen on the way."""
    config = json.loads(Path(CONFIG).read_text())
    container, cards = config["docker_container"], config["gpu_ids"]
    bad = dict(config, server_flags=f"{config.get('server_flags', '')} --a-flag-no-framework-has 1")
    claude_loop._stop_server(config, container, cards)
    began = time.monotonic()
    pid = claude_loop._start_server(bad)
    healthy = claude_loop._wait_healthy(bad, WAIT_S)
    waited = time.monotonic() - began
    seen = workspace.run_in(
        container,
        [
            "bash",
            "-c",
            f"head -3 /proc/{pid}/status 2>&1; ps -o pid,ppid,stat,args "
            f"-p 1,{pid} 2>&1; tail -n 3 /tmp/server.log 2>&1",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout
    print(f"\n[gpu smoke] failed start: pid {pid}, healthy {healthy}, waited {waited:.0f} s; the process:\n{seen}")
    claude_loop._stop_server(bad, container, cards)
    return {"config": bad, "pid": pid, "healthy": healthy, "waited": waited}


def test_a_server_that_fails_at_its_start_is_seen_dead_within_a_few_polls(failed):
    """Also where the container's first process does not reap (``sleep infinity`` without ``docker run --init``): the
    dead server is then a zombie, still in /proc, and is read as dead by its state (F4)."""
    assert failed["pid"] > 0, "the launch gave no PID"
    assert failed["healthy"] is False
    assert failed["waited"] < SEEN_S, f"a server that died at its start was waited for {failed['waited']:.0f} s"


def test_the_stop_after_a_failed_start_leaves_nothing_and_the_card_free(failed):
    config = failed["config"]
    assert claude_loop._own_server_processes(config, config["docker_container"]) == [], "nothing of it runs"
    used = watch.gpu_vram_used(config["gpu_ids"])
    assert sorted(used) == sorted(watch._gpu_ids(config["gpu_ids"])), f"rocm-smi read not every card: {used}"
    assert all(gb < claude_loop.HELD_GB for gb in used.values()), f"the card holds memory: {used}"
