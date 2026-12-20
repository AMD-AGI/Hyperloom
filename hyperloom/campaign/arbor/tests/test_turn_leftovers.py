# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What a turn starts, the turn ends; a server that cannot start on
cards another process holds is not measured, not reverted."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from arbor.execute import turns
from arbor.policy import claude_loop

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")


def _sleeper(tag: str | None, argv: tuple = ("sleep", "60")) -> subprocess.Popen:
    env = dict(os.environ)
    if tag:
        env[turns.TURN_ENV] = tag
    return subprocess.Popen(list(argv), env=env)


def test_a_process_the_turn_left_running_is_found_and_stopped():
    tag = turns.new_tag("agent")
    left, other = _sleeper(tag), _sleeper(None)
    try:
        time.sleep(0.2)
        assert left.pid in turns.leftovers(tag) and other.pid not in turns.leftovers(tag)
        assert turns.end_turn(tag, "agent", grace=5) == ([left.pid], [])
        assert left.wait(timeout=10) is not None
        assert other.poll() is None
    finally:
        for p in (left, other):
            p.kill()
            p.wait()


def test_the_server_turn_keeps_its_server():
    tag = turns.new_tag("server")
    server = _sleeper(tag)
    try:
        time.sleep(0.2)
        assert turns.end_turn(tag, "server") == ([], [])
        assert server.poll() is None
    finally:
        server.kill()
        server.wait()


def test_a_server_stop_ends_what_this_arbors_server_turns_left():
    ours, theirs = _sleeper(turns.new_tag("server")), _sleeper(f"1-server-{time.time_ns()}")    # another Arbor's
    try:
        time.sleep(0.2)
        assert turns.end_kept("server", grace=5) == ([ours.pid], [])
        assert ours.wait(timeout=10) is not None and theirs.poll() is None
    finally:
        for p in (ours, theirs):
            p.kill()
            p.wait()


def test_never_sigkill_what_ignores_sigterm():
    tag = turns.new_tag("agent")
    stubborn = _sleeper(tag, ("bash", "-c", "trap '' TERM; sleep 60"))
    try:
        time.sleep(0.3)
        pids = turns.leftovers(tag)
        stopped, running = turns.end_turn(tag, "agent", grace=0.5)
        assert stopped == pids and running == pids and stubborn.poll() is None
    finally:
        stubborn.kill()
        stubborn.wait()


def test_held_cards_and_host_memory_stop_a_start(monkeypatch):
    from arbor.execute import watch
    monkeypatch.setattr(watch, "gpu_vram_used", lambda ids=None: {0: 70, 1: 2, 2: 68, 3: 1})
    assert claude_loop._lease_held({}, "@host", [0, 1, 2, 3]) == "GPU 0 holds 70 GB, 2 holds 68 GB"
    monkeypatch.setattr(watch, "gpu_vram_used", lambda ids=None: {0: 1, 1: 2})
    assert claude_loop._lease_held({}, "@host", [0, 1]) == ""
    monkeypatch.setattr(claude_loop.server, "_mem_available_gb", lambda container: 900.0)
    assert "host memory: 900 GB available, the server pins 1400 GB" in claude_loop._lease_held(
        {"server_host_memory_gb": 1400}, "@host", [0, 1])
    assert claude_loop._lease_held({"server_host_memory_gb": 800}, "@host", [0, 1]) == ""


def test_under_a_host_only_the_leased_cards_are_read(monkeypatch):
    from arbor.execute import watch
    calls = []
    monkeypatch.setattr(watch, "gpu_vram_used", lambda ids=None: calls.append(ids) or {5: 200})
    component = {"mode": "component"}
    assert claude_loop._lease_held(component, "@host", None) == ""      # no lease named: the host's cards are not read
    assert calls == []
    assert claude_loop._lease_held(component, "@host", [5]) == "GPU 5 holds 200 GB"
    assert calls == [[5]]


def test_under_a_host_the_leased_ids_are_read_through_its_masks(monkeypatch, capsys):
    """The second lease on a node (ROCR_VISIBLE_DEVICES=2,3, ids 0,1) reads cards 2 and 3, not the first lease's."""
    from arbor.execute import watch
    calls = []
    node = {0: 252, 1: 252, 2: 3, 3: 3}                  # cards 0 and 1: the first lease's bench
    monkeypatch.setattr(watch, "gpu_vram_used", lambda ids=None: calls.append(ids) or {i: node[i] for i in ids or node})
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2,3")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(claude_loop.server, "_UNMAPPED", set())
    component = {"mode": "component"}
    assert claude_loop._lease_held(component, "@host", "0,1") == "" and calls == [[2, 3]], "the leased cards are free"
    node[3] = 200
    assert claude_loop._lease_held(component, "@host", "0,1") == "GPU 3 holds 200 GB", "named as the node's card"
    calls.clear()
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "GPU-4f1a2b3c,GPU-77aa0e12")
    assert claude_loop._lease_held(component, "@host", "0,1") == "" and calls == [], "unmapped: no card read"
    assert claude_loop._lease_held(component, "@host", "0,1") == ""
    assert capsys.readouterr().err.count("cannot be mapped to the node's cards") == 1, "said once"


def test_an_unreadable_card_holds_nothing(monkeypatch):
    from arbor.execute import watch

    def missing(ids=None):
        raise FileNotFoundError(2, "No such file or directory", "rocm-smi")
    monkeypatch.setattr(watch, "gpu_vram_used", missing)
    assert claude_loop._lease_held({}, "@host", [0]) == ""


# ── after Arbor stops its own server, the cards are waited on while they are still being given back ──────────────────

def _release(monkeypatch, readings, alive=None, cap=2.0, stall=0.05):
    from arbor.execute import watch
    seq = list(readings)
    monkeypatch.setattr(watch, "gpu_vram_used", lambda ids=None: {0: seq.pop(0) if len(seq) > 1 else seq[0]})
    monkeypatch.setattr(claude_loop.server, "_server_alive", lambda config: alive)
    monkeypatch.setattr(claude_loop.server, "LEASE_POLL_S", 0)
    monkeypatch.setattr(claude_loop.server, "LEASE_STALL_S", stall)
    monkeypatch.setattr(claude_loop.server, "LEASE_RELEASE_CAP_S", cap)


def test_a_slow_unload_is_waited_out_while_the_memory_falls(monkeypatch, capsys):
    # A large model still held about 250 GB 120 s after its stop; the old check called that another process's.
    _release(monkeypatch, [252, 240, 180, 90, 30, 4])
    assert claude_loop._lease_held_after_stop({}, "@host", [0]) == ""
    assert "The cards are free after" in capsys.readouterr().err


def test_the_last_of_a_server_s_memory_draining_a_gb_at_a_time_is_still_falling(monkeypatch, capsys):
    """With no process on the cards, a driver gives back a stopped server's last GBs in steps of one, far apart, then
    all at once. A step of exactly one GB counts as falling: uncounted, the wait stalls just before the cards are
    free, and the next start is refused as another process's cards."""
    class Clock:
        t = 0.0

        def monotonic(self):
            return self.t

        def sleep(self, seconds):
            self.t += seconds
    clock = Clock()

    def card(ids=None):     # whole GB, as the cards are read: 13, 12, 11, then 10 for a minute, then free
        return {0: 13 if clock.t < 20 else 12 if clock.t < 50 else 11 if clock.t < 80 else 10 if clock.t < 140 else 0}
    from arbor.execute import watch
    monkeypatch.setattr(watch, "gpu_vram_used", card)
    monkeypatch.setattr(claude_loop.server, "_server_alive", lambda config: None)
    monkeypatch.setattr(claude_loop.server, "time", clock)

    assert claude_loop._lease_held_after_stop({}, "@host", [0]) == ""
    assert "The cards are free after 140 s" in capsys.readouterr().err

    clock.t = 0.0
    monkeypatch.setattr(watch, "gpu_vram_used", lambda ids=None: {0: 13 if clock.t < 20 else 12})
    assert claude_loop._lease_held_after_stop({}, "@host", [0]) == "GPU 0 holds 12 GB", "one step, then a tenant's"
    assert clock.t == 140, "a stall is still LEASE_STALL_S after the last step"


def test_memory_that_stops_falling_is_another_process_s(monkeypatch):
    import time
    _release(monkeypatch, [70, 70, 70], stall=0.05)
    t = time.monotonic()
    assert claude_loop._lease_held_after_stop({}, "@host", [0]) == "GPU 0 holds 70 GB"
    assert time.monotonic() - t < 1.5, "a stall ends the wait well before the cap"


def test_our_server_still_exiting_keeps_the_wait_going_up_to_the_cap(monkeypatch):
    import time
    _release(monkeypatch, [250, 250], alive=True, cap=0.3, stall=0.05)
    t = time.monotonic()
    assert claude_loop._lease_held_after_stop({}, "@host", [0]) == "GPU 0 holds 250 GB"
    assert time.monotonic() - t >= 0.3, "no stall while our own server still runs"


def test_nothing_held_returns_at_once(monkeypatch):
    _release(monkeypatch, [2])
    assert claude_loop._lease_held_after_stop({}, "@host", [0]) == ""
