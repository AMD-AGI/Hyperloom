# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A server the harness saw healthy this iteration that stops answering hung or died under the change: a REVERT, not
NOT MEASURED. One campaign's switch hung the server twice and was booked as the harness's failure both times."""

from __future__ import annotations

import http.server
import logging
import threading
from pathlib import Path

import pytest

from arbor.measure import gate
from arbor.measure.gate import NOT_MEASURED, REVERT, Claim, Evidence, Kept, Reading, run_gate
from arbor.policy import claude_loop
from arbor.state import CampaignState

OBJ = {"kind": "maximize_perf", "metric": "tput", "direction": "max", "measurement": {}}
LOST = {"probe": [0, 0, 0], "alive": True, "signals": ["Watchdog caught collective operation timeout"]}
OK_BENCH = {"status": "ok", "tput": 100.0}


@pytest.mark.parametrize("bench, correctness, what", [
    (OK_BENCH, {"passed": False, "error": "smoke request: HTTP 000"}, "correctness: smoke request: HTTP 000"),
    ({"status": "failed", "error": "replay stalled"}, {"passed": True}, "bench: replay stalled"),
    ({"status": "ok", "tput": 0.0, "num_requests_successful": 0}, {"passed": True}, "bench: tput=0.0"),
])
def test_a_lost_server_is_the_changes_failure(bench, correctness, what) -> None:
    res = run_gate(OBJ, Reading(bench, correctness, True), Kept(90.0), Claim(claim_class="B"), Evidence(lost=LOST))
    assert res.verdict == REVERT and res.revert_tree
    assert res.reason.startswith(f"the server hung or died under this change ({what}")
    assert "one-token requests then got no answer, no answer, no answer" in res.reason
    assert "its log: Watchdog caught collective operation timeout" in res.reason
    # Without the evidence, as before: the harness's failure.
    assert run_gate(OBJ, Reading(bench, correctness, True), Kept(90.0), Claim(claim_class="B")).verdict == NOT_MEASURED


def test_the_reason_names_a_dead_process_and_server_errors() -> None:
    why = gate.lost_reason("bench: x", {"probe": [503, 0, 502], "alive": False, "signals": []})
    assert "got 503, no answer, 502; its process is gone" in why and "its log" not in why


def _probe(monkeypatch, codes: list[int]):
    calls = []
    monkeypatch.setattr(claude_loop.control, "LOST_GAP_S", 0)
    monkeypatch.setattr(claude_loop.control, "_one_token", lambda cfg: calls.append(1) or codes[len(calls) - 1])
    monkeypatch.setattr(claude_loop.control, "_server_log_tail", lambda *a, **k: "ok\nGPU Hang detected\n")
    monkeypatch.setattr(claude_loop.control, "_server_alive", lambda cfg: None)
    return calls


def test_the_server_is_asked_for_one_token_only_after_a_failure_it_explains(monkeypatch) -> None:
    calls = _probe(monkeypatch, [0, 0, 0])
    lost = claude_loop._server_lost({}, "c", claude_loop._Results({"status": "failed", "error": "x"},
                                                                  {"passed": True}, "tput"))
    assert lost == {"probe": [0, 0, 0], "alive": None, "signals": ["GPU Hang detected"]} and len(calls) == 3
    calls = _probe(monkeypatch, [0, 200, 0])
    assert claude_loop._server_lost({}, "c", claude_loop._Results(OK_BENCH, {"passed": False, "error": "HTTP 000"},
                                                                  "tput")) is None
    assert len(calls) == 2, "an answer ends the probe: the server is there"
    calls = _probe(monkeypatch, [404, 0, 0])
    assert claude_loop._server_lost({}, "c", claude_loop._Results(OK_BENCH, {"passed": False, "error": "HTTP 404"},
                                                                  "tput")) is None, \
        "another served name: the harness's case, as before"
    calls = _probe(monkeypatch, [0, 0, 0])
    assert claude_loop._server_lost({}, "c", claude_loop._Results(OK_BENCH, {"passed": True}, "tput")) is None \
        and calls == [], "nothing failed: nothing asked"
    assert claude_loop._server_lost({}, "c", claude_loop._Results(
        OK_BENCH, {"passed": False, "error": "wrong answer"}, "tput")) is None, \
        "a real correctness failure is a REVERT already"
    assert claude_loop._server_lost({}, "c", claude_loop._Results({"status": "skipped"}, None, "tput")) is None, \
        "a read-only probe"
    assert claude_loop._server_lost({}, "c", claude_loop._Results({"status": "failed"}, None, "tput"),
                                    timed_out=True) is not None


def test_a_log_that_cannot_be_read_still_gives_the_evidence_and_is_said_at_debug(monkeypatch, caplog) -> None:
    """The server's log is evidence, never a verdict: one that cannot be read after the server stopped answering
    leaves the probe's codes and no signal, and the failure is one debug line with its traceback."""
    _probe(monkeypatch, [0, 0, 0])

    def unreadable(*a, **k):
        raise OSError("the log is gone")

    monkeypatch.setattr(claude_loop.control, "_server_log_tail", unreadable)
    with caplog.at_level(logging.DEBUG, logger=claude_loop.__name__):
        lost = claude_loop._server_lost({}, "c", claude_loop._Results({"status": "failed", "error": "x"},
                                                                      {"passed": True}, "tput"))
    assert lost == {"probe": [0, 0, 0], "alive": None, "signals": []}
    said = [r for r in caplog.records if r.getMessage() == "the server's log was not read after it stopped answering"]
    assert len(said) == 1 and said[0].levelno == logging.DEBUG and said[0].exc_info


class _Handler(http.server.BaseHTTPRequestHandler):
    code = 200

    def do_POST(self):  # the stdlib's name
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(self.code)
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *a):
        pass


def test_the_one_token_request_reads_the_answer_or_none(monkeypatch) -> None:
    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_address[1]
        assert claude_loop._one_token({"port": port, "model_name": "m"}) == 200
        _Handler.code = 404
        assert claude_loop._one_token({"port": port, "model_name": "m"}) == 404
    finally:
        server.shutdown()
        _Handler.code = 200
    monkeypatch.setattr(claude_loop.control, "LOST_TIMEOUT_S", 2)
    assert claude_loop._one_token({"port": port, "model_name": "m"}) == 0, "nothing listening: no answer"


def test_a_bench_turn_past_its_cap_on_a_lost_server_is_booked_revert(tmp_path: Path, monkeypatch) -> None:
    done = []
    monkeypatch.setattr(claude_loop.control, "_stop_server", lambda *a, **k: done.append("stop"))
    monkeypatch.setattr(claude_loop.control, "_safe_revert", lambda *a, **k: done.append("revert"))
    state = CampaignState()
    out = claude_loop._lost_revert(claude_loop._Pass(state, {}, "c", tmp_path, 4), "SWITCH=1", "/ws", "the server hung",
                                   LOST)
    assert out["decision"] == "REVERT" and done == ["stop", "revert"]
    row = state.lessons[-1]
    assert row["decision"] == "REVERT" and row["reason"] == "the server hung" and row["server_lost"] == LOST
