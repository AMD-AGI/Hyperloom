# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The bench starts on a cold prefix cache (arbor/policy/claude_loop.py, ``_cold_cache``): the framework's flush
endpoint when it answers, else a restart of the same tree; ``bench_cache: warm`` keeps today's warm server."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from arbor.policy import claude_loop


@pytest.fixture
def server():
    """A local server with SGLang's flush endpoint: 400 for the first ``busy`` calls (requests still running), then
    200; every other path answers 404."""
    state = {"busy": 0, "calls": [], "metrics": None}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/metrics" and state["metrics"] is not None:
                body = state["metrics"].encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            state["calls"].append(self.path)
            if self.path != "/flush_cache":
                self.send_response(404)
            elif state["busy"] > 0:
                state["busy"] -= 1
                self.send_response(400)
            else:
                self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1], state
    httpd.shutdown()


def test_sglang_s_flush_is_used_and_retried_while_requests_run(server, monkeypatch):
    port, state = server
    monkeypatch.setattr(claude_loop.time, "sleep", lambda s: None)
    state["busy"] = 2
    cfg = {"framework": "sglang", "port": port}
    assert claude_loop._cold_cache(cfg, "", None) == ("flushed", "POST /flush_cache")
    assert state["calls"] == ["/flush_cache"] * 3


def test_without_a_flush_endpoint_the_same_tree_is_started_again(server, monkeypatch):
    """vLLM answers /reset_prefix_cache only in its dev mode: a 404 means a restart, here standalone."""
    port, state = server
    did: list[str] = []
    monkeypatch.setattr(claude_loop.restarts, "_stop_server", lambda *a, **k: did.append("stop"))
    monkeypatch.setattr(claude_loop.restarts, "_lease_held_after_stop", lambda *a, **k: did.append("lease") or "")
    monkeypatch.setattr(claude_loop.restarts, "_start_server", lambda config, *a, **k: did.append("start") or 1234)
    monkeypatch.setattr(claude_loop.restarts, "_wait_healthy",
                        lambda config, timeout=600: did.append("healthy") or True)
    cfg = {"framework": "vllm", "port": port, "docker_container": "c"}
    mode, why = claude_loop._cold_cache(cfg, "c", [0])
    assert (mode, did, state["calls"]) == ("restarted", ["stop", "lease", "start", "healthy"], ["/reset_prefix_cache"])


def test_a_restart_that_does_not_come_back_says_why(server, monkeypatch):
    """What S4's serve reads, with ours stopped: cards another process holds, a wait the deadline bounded, else lost."""
    port, _ = server
    cfg = {"framework": "vllm", "port": port, "docker_container": "c"}
    leases: list[str] = []
    monkeypatch.setattr(claude_loop.restarts, "_stop_server", lambda *a, **k: None)
    monkeypatch.setattr(claude_loop.restarts, "_lease_held_after_stop", lambda *a, **k: leases.pop(0) if leases else "")
    started: list[int] = []
    monkeypatch.setattr(claude_loop.restarts, "_start_server", lambda config, *a, **k: started.append(1) or 1234)
    monkeypatch.setattr(claude_loop.restarts, "_wait_healthy", lambda config, timeout=600: False)
    assert claude_loop._cold_cache(cfg, "c", [0])[0] == "lost"
    leases[:] = ["GPU 0 holds 40 GB"]                         # held once ours is stopped: never started again
    started.clear()
    mode, why = claude_loop._cold_cache(cfg, "c", [0])
    assert (mode, started) == ("node_busy", []) and "GPU 0 holds 40 GB" in why
    leases[:] = ["", "GPU 0 holds 40 GB"]                     # held after a start that never answered
    assert claude_loop._cold_cache(cfg, "c", [0])[0] == "node_busy"
    leases[:] = ["GPU 0 holds 276 GB"]                        # held by a server of ours that did not stop
    monkeypatch.setattr(claude_loop.server, "_own_server_processes",
                        lambda config, container: ["4221 VLLM::EngineCore"])
    mode, why = claude_loop._cold_cache(cfg, "c", [0])
    assert mode == "stuck" and claude_loop.STUCK_MARK in why and "4221 VLLM::EngineCore" in why
    monkeypatch.setattr(claude_loop.server, "_own_server_processes", lambda config, container: [])
    for bound, says in (("deadline", "the deadline"), ("handoff", "the hand-off time")):   # a host's bound cut the wait
        monkeypatch.setattr(claude_loop.component, "bound_name",
                            lambda config, phase, _b=bound, **k: _b if phase == "server" else None)
        assert claude_loop._cold_cache(cfg, "c", [0]) == (
            bound, f"{says} cut the wait for the server started again for a cold cache")


VLLM_METRICS = """# HELP vllm:prompt_tokens_total Number of prefill tokens processed.
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{{engine="0",model_name="m"}} {a}
vllm:prompt_tokens_total{{engine="1",model_name="m"}} {b}
vllm:prompt_tokens_created{{engine="0",model_name="m"}} 1.79e+09
"""


def test_a_server_that_has_served_little_is_left_as_it_is(server, monkeypatch):
    """A fresh boot that served only probes: no flush, no restart; the counter is summed over its label sets, and its
    `_created` series is not counted."""
    port, state = server
    restarted: list[str] = []
    monkeypatch.setattr(claude_loop.restarts, "_stop_server", lambda *a, **k: restarted.append("stop"))
    state["metrics"] = VLLM_METRICS.format(a="1200.0", b="800.0")
    mode, why = claude_loop._cold_cache({"framework": "vllm", "port": port, "docker_container": "c"}, "c", [0])
    assert (mode, restarted, state["calls"]) == ("fresh", [], [])
    assert "2000 prompt tokens" in why
    cfg = {"framework": "vllm", "port": port, "docker_container": "c", "bench_cache_fresh_tokens": 1000}
    monkeypatch.setattr(claude_loop.restarts, "_lease_held_after_stop", lambda *a, **k: "")
    monkeypatch.setattr(claude_loop.restarts, "_start_server", lambda config, *a, **k: 1234)
    monkeypatch.setattr(claude_loop.restarts, "_wait_healthy", lambda config, timeout=600: True)
    assert claude_loop._cold_cache(cfg, "c", [0])[0] == "restarted"        # over the config's own limit


def test_a_server_that_has_served_a_replay_is_emptied(server, monkeypatch):
    port, state = server
    state["metrics"] = VLLM_METRICS.format(a="3000000.0", b="0.0")
    monkeypatch.setattr(claude_loop.restarts, "_stop_server", lambda *a, **k: None)
    monkeypatch.setattr(claude_loop.restarts, "_lease_held_after_stop", lambda *a, **k: "")
    monkeypatch.setattr(claude_loop.restarts, "_start_server", lambda config, *a, **k: 1234)
    monkeypatch.setattr(claude_loop.restarts, "_wait_healthy", lambda config, timeout=600: True)
    assert claude_loop._cold_cache({"framework": "vllm", "port": port, "docker_container": "c"}, "c", [0])[0] == \
        "restarted"
    state["metrics"] = "sglang:prompt_tokens_total{model_name=\"m\"} 5000000.0\n"
    assert claude_loop._cold_cache({"framework": "sglang", "port": port}, "", None)[0] == "flushed"


def test_a_counter_that_cannot_be_read_counts_as_served(server):
    port, state = server                            # no /metrics: 404
    assert claude_loop._served_prompt_tokens({"framework": "vllm", "port": port}) is None
    state["metrics"] = "some_other_metric 12.0\n"
    assert claude_loop._served_prompt_tokens({"framework": "vllm", "port": port}) is None


def test_bench_cache_warm_keeps_the_server_as_it_is(server):
    port, state = server
    assert claude_loop._cold_cache({"framework": "sglang", "port": port, "bench_cache": "warm"}, "", None) == \
        ("warm", "bench_cache: warm")
    assert state["calls"] == []
