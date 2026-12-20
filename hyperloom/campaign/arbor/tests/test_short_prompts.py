# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Slice 3: the short-prompt check (arbor/measure/short_prompts.py) against a fake server.

The fake serves /v1/models, /tokenize and /v1/completions. Its answers are a function of the
prompt's token ids, so two healthy "processes" agree; a defective one corrupts prompts shorter
than 8 tokens, as AITER's mha_batch_prefill once did in some processes.
"""

from __future__ import annotations

import json
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from arbor.measure import short_prompts as sp


class _Fake(BaseHTTPRequestHandler):
    state = {"defect": False, "ids": True, "fail": False, "corrupt_first": set()}

    def log_message(self, *a):
        pass

    def _send(self, doc, code=200):
        body = json.dumps(doc).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"data": [{"id": "model-a"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            self._send({"tokens": [zlib.crc32(w.encode()) % 50000 for w in req["prompt"].split()]})
            return
        if self.state["fail"]:
            self._send({"error": "boom"}, 500)
            return
        p = req["prompt"]
        out = [(sum(p) * 31 + k * len(p)) % 1000 for k in range(req["max_tokens"])]
        if (self.state["defect"] and len(p) < 8) or p[0] in self.state["corrupt_first"]:
            out[0] += 1
        toks = [f"token_id:{t}" for t in out] if self.state["ids"] else [f"t{t}" for t in out]
        self._send({"choices": [{"text": " ".join(map(str, out)), "logprobs": {"tokens": toks}}]})


class _Server(ThreadingHTTPServer):
    request_queue_size = 128          # the batched half arrives at once
    daemon_threads = True


@pytest.fixture
def server():
    _Fake.state.update(defect=False, ids=True, fail=False, corrupt_first=set())
    httpd = _Server(("127.0.0.1", 0), _Fake)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield httpd.server_address[1], _Fake.state
    httpd.shutdown()


def _tok(base):
    return sp.tokenizer(base, "model-a")


def test_the_prompt_set_is_mbs_shape_and_the_same_every_time(server):
    port, _ = server
    base = f"http://127.0.0.1:{port}"
    a, b = sp.build_prompts(_tok(base)), sp.build_prompts(_tok(base))
    assert a == b and len(a) == 64
    assert [p["length"] for p in a] == list(sp.LENGTHS[sp.SEQUENTIAL]) + list(sp.LENGTHS[sp.BATCHED])
    assert all(len(p["tokens"]) == p["length"] for p in a)
    assert len({p["tokens"][0] for p in a}) == 64          # no prompt is another's prefix
    assert [p["mode"] for p in a].count(sp.BATCHED) == 32


def test_two_healthy_processes_agree_and_a_defective_one_does_not(server, tmp_path):
    port, state = server
    base = f"http://127.0.0.1:{port}"
    prompts = sp.session_prompts(tmp_path, base, "model-a")
    assert (tmp_path / "short_prompts" / "prompts.json").is_file()
    one, two = sp.probe(base, prompts, 60), sp.probe(base, prompts, 60)
    assert one["complete"] and one["answered"] == 64
    assert sp.compare(one, two) == {"compared": 64, "by": "token ids", "differ": 0, "first_difference": {}}
    state["defect"] = True
    bad = sp.compare(one, sp.probe(base, prompts, 60))
    short = sum(p["length"] < 8 for p in prompts)
    assert bad["differ"] == short and set(bad["first_difference"].values()) == {0}


def test_without_token_ids_the_text_is_compared(server, tmp_path):
    port, state = server
    base = f"http://127.0.0.1:{port}"
    state["ids"] = False
    prompts = sp.session_prompts(tmp_path, base, "model-a")
    res = sp.compare(sp.probe(base, prompts, 60), sp.probe(base, prompts, 60))
    assert res["by"] == "text" and res["differ"] == 0


def _iteration(tmp_path, port, name="iter_1"):
    session, iter_dir = tmp_path / "s", tmp_path / "s" / name
    iter_dir.mkdir(parents=True, exist_ok=True)
    doc = sp.probe_iteration({"port": port}, session, iter_dir, 60)
    assert doc["complete"]
    return session, iter_dir


def test_the_first_keep_sets_the_floor_and_a_later_defect_is_refused(server, tmp_path):
    port, state = server
    session, i1 = _iteration(tmp_path, port, "iter_1")
    rec = sp.check_keep({"port": port}, session, i1, relaunch=lambda: True, probe_seconds=lambda: 60)
    assert rec["verdict"] == "floor" and rec["floor"] == 0
    assert json.loads((session / "short_prompts" / "floor.json").read_text())["floor"] == 0
    session, i2 = _iteration(tmp_path, port, "iter_2")
    rec = sp.check_keep({"port": port}, session, i2, relaunch=lambda: True, probe_seconds=lambda: 60)
    assert rec["verdict"] == "ok"
    session, i3 = _iteration(tmp_path, port, "iter_3")      # its own process healthy...

    def second_process_defective():
        state["defect"] = True                              # ...the second one in three not
        return True
    rec = sp.check_keep({"port": port}, session, i3, relaunch=second_process_defective,
                        probe_seconds=lambda: 60)
    assert rec["verdict"] == "defect" and rec["differ"] > 0 and "floor 0" in rec["reason"]
    assert (i3 / "short_prompts_2.json").is_file()
    assert json.loads((i3 / "short_prompts_check.json").read_text())["verdict"] == "defect"


@pytest.mark.parametrize("why", ["unfinished", "no_boot", "no_time", "second_fails"])
def test_a_check_that_cannot_finish_refuses_nothing(server, tmp_path, why):
    port, state = server
    session, i1 = _iteration(tmp_path, port)
    relaunched = []
    if why == "unfinished":
        (i1 / "short_prompts.json").write_text(json.dumps({"complete": False, "answered": 3, "prompts": 64}))

    def relaunch():
        relaunched.append(1)
        if why == "second_fails":
            state["fail"] = True
        return why != "no_boot"
    rec = sp.check_keep({"port": port}, session, i1, relaunch=relaunch,
                        probe_seconds=lambda: 0 if why == "no_time" else 60)
    assert rec["verdict"] == "not_run" and rec["reason"]
    assert bool(relaunched) == (why != "unfinished")         # no boot spent on an unfinished probe
    assert not (session / "short_prompts" / "floor.json").exists()


def test_a_probe_with_no_server_is_recorded_not_raised(tmp_path):
    doc = sp.probe_iteration({"port": 1}, tmp_path / "s", tmp_path, 5)
    assert doc["complete"] is False and doc["error"]
    assert json.loads((tmp_path / "short_prompts.json").read_text())["complete"] is False


def test_batched_differences_alone_refuse_nothing(server, tmp_path):
    # On one model an unchanged tree's two boots answered many of the batched prompts
    # differently and none sent one at a time: only the latter gate.
    port, state = server
    session, i1 = _iteration(tmp_path, port, "iter_1")
    assert sp.check_keep({"port": port}, session, i1, relaunch=lambda: True,
                         probe_seconds=lambda: 60)["floor"] == 0
    prompts = json.loads((session / "short_prompts" / "prompts.json").read_text())["prompts"]
    session, i2 = _iteration(tmp_path, port, "iter_2")

    def noisy_boot():
        state["corrupt_first"] = {p["tokens"][0] for p in prompts if p["mode"] == sp.BATCHED}
        return True
    rec = sp.check_keep({"port": port}, session, i2, relaunch=noisy_boot, probe_seconds=lambda: 60)
    assert rec["verdict"] == "ok" and (rec["sequential"], rec["batched"]) == (0, 32)
    assert "32 of 32 batched differ (recorded only)" in rec["reason"]

    def one_single_prompt_wrong():
        state["corrupt_first"] = {next(p for p in prompts if p["mode"] == sp.SEQUENTIAL and p["length"] == 9)["tokens"][0]}
        return True
    state["corrupt_first"] = set()
    session, i3 = _iteration(tmp_path, port, "iter_3")
    rec = sp.check_keep({"port": port}, session, i3, relaunch=one_single_prompt_wrong,
                        probe_seconds=lambda: 60)
    assert rec["verdict"] == "defect" and rec["sequential"] == 1 and "1 of 32" in rec["reason"]


@pytest.mark.parametrize("launch", [
    {"server_env": {"SGLANG_SIMULATE_ACC_LEN": "3.5"}},
    {"server_flags": "--speculative-config '{\"rejection_sample_method\": \"synthetic\"}'"},
])
def test_a_launch_that_simulates_acceptance_is_never_refused_and_spends_no_boot(server, tmp_path, launch):
    """Its outputs are not the model's own, and two processes disagree whatever the tree: the check refuses
    nothing there, as MB records short-prompt answers only on AgentX, and no second boot is spent."""
    port, state = server
    session, i1 = _iteration(tmp_path, port)
    booted: list = []
    rec = sp.check_keep({"port": port, **launch}, session, i1, relaunch=lambda: booted.append(1) or True,
                        probe_seconds=lambda: 60)
    assert rec["verdict"] == "not_run" and booted == [], rec
    assert "simulates speculative acceptance" in rec["reason"]
    assert not (session / "short_prompts" / "floor.json").exists(), "no floor from a noisy launch"
    assert json.loads((i1 / "short_prompts_check.json").read_text())["verdict"] == "not_run"


# ── the second process must be a second process ───────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("where", ["a named container", "the agent's own server on the host"])
def test_a_relaunch_that_cannot_stop_the_first_server_gives_no_verdict_and_boots_nothing(server, tmp_path,
                                                                                          monkeypatch, where):
    """In a named container, and for a server the agent started, Arbor has no PID file of the server: its stop
    stops nothing, the first server keeps the port, and it answers the health wait for the second. The check then
    asked the same warm process twice and booked the difference as the change's defect. It must give no verdict
    (the KEEP stands), and spend no boot on a launch that cannot take the port."""
    from arbor.policy import claude_loop
    port, state = server
    session = tmp_path / "s"
    config = {"port": port, "session_root": str(session),
              **({"docker_container": "c1"} if where == "a named container" else {})}
    session, i1 = _iteration(tmp_path, port, "iter_1")
    assert sp.check_keep(config, session, i1, relaunch=lambda: True, probe_seconds=lambda: 60)["verdict"] == "floor"
    boots = []
    monkeypatch.setattr(claude_loop.restarts, "_start_server", lambda config, extra_env=None: boots.append(1) or 4242)
    session, i2 = _iteration(tmp_path, port, "iter_2")
    state["corrupt_first"] = {p["tokens"][0] for p in json.loads(
        (session / "short_prompts" / "prompts.json").read_text())["prompts"]}     # the warm process, asked again
    rec = sp.check_keep(config, session, i2, relaunch=lambda: claude_loop._relaunch_own_server(config),
                        probe_seconds=lambda: 60)
    assert rec["verdict"] == "not_run", rec
    assert "first server still answers" in rec["reason"] and boots == []
    assert not (i2 / "short_prompts_2.json").exists()


def test_a_relaunch_whose_first_server_went_down_boots_the_second(server, tmp_path, monkeypatch):
    """Arbor's own server, stopped by its PID file: nothing answers between the stop and the new boot, and the
    second process is probed as before."""
    from arbor.execute import preflight
    from arbor.policy import claude_loop
    port, _ = server
    config = {"port": port, "session_root": str(tmp_path / "s")}
    down, boots = [True], []
    monkeypatch.setattr(preflight, "stop_own_server", lambda pid_file, timeout=120: {"status": "stopped"})
    real_curl = claude_loop._curl
    monkeypatch.setattr(claude_loop.restarts, "_curl", lambda config, args, timeout, **kw: (
        type("R", (), {"returncode": 7})() if down[0] else real_curl(config, args, timeout, **kw)))
    monkeypatch.setattr(claude_loop.server, "_curl", lambda config, args, timeout, **kw: (
        type("R", (), {"returncode": 7})() if down[0] else real_curl(config, args, timeout, **kw)))

    def start(config, extra_env=None):
        boots.append(1)
        down[0] = False
        return 4242
    monkeypatch.setattr(claude_loop.restarts, "_start_server", start)
    assert claude_loop._relaunch_own_server(config) is True and boots == [1]
