# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What the harness asks a server it started (arbor/policy/claude_loop.py): whether it still runs in its container
(``_container_server_alive``) or on the host (``_server_alive``), whether it is healthy within a bound
(``_poll_healthy``), its cache flushed (``_flush_cache``), the prompt tokens it served (``_served_prompt_tokens``),
and the line each wait leaves (``_note_wait``). curl, ``docker exec`` and the clock are stand-ins: nothing listens,
nothing sleeps."""

from __future__ import annotations

import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from arbor import component
from arbor.execute import workspace
from arbor.policy import claude_loop

CONTAINER = {"docker_container": "box", "port": 8123}
#: The real probes: conftest.py answers the flush and the counter for every other test's fake server.
FLUSH, PROMPT_TOKENS = claude_loop._flush_cache, claude_loop._served_prompt_tokens


@pytest.fixture(autouse=True)
def _the_real_probes(monkeypatch):
    monkeypatch.setattr(claude_loop.restarts, "_flush_cache", FLUSH)
    monkeypatch.setattr(claude_loop.restarts, "_served_prompt_tokens", PROMPT_TOKENS)


class Clock:
    """``time.time``/``time.monotonic``/``time.sleep`` for the module: a sleep moves the clock, nothing waits."""

    def __init__(self, monkeypatch, now: float = 1000.0):
        self.now, self.slept = now, []
        monkeypatch.setattr(claude_loop.time, "time", lambda: self.now)
        monkeypatch.setattr(claude_loop.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(claude_loop.time, "sleep", self.sleep)

    def sleep(self, s):
        self.slept.append(s)
        self.now += s


def _curl_answers(monkeypatch, *answers):
    """``_curl`` answering in turn: an int is curl's exit, a string what it printed (exit 0), an exception raised."""
    asked = []

    def curl(config, args, timeout, **kw):
        asked.append(args)
        a = answers[min(len(asked), len(answers)) - 1]
        if isinstance(a, BaseException):
            raise a
        if isinstance(a, int):
            return SimpleNamespace(returncode=a, stdout="")
        return SimpleNamespace(returncode=0, stdout=a)
    monkeypatch.setattr(claude_loop.restarts, "_curl", curl)
    monkeypatch.setattr(claude_loop.server, "_curl", curl)
    return asked


# ── does it still run ────────────────────────────────────────────────────────────────────────────────────────────

def _in_container(monkeypatch, *codes):
    """``docker exec`` answering with these exits, in turn: the /proc check first, then each pgrep. An answer is an
    exit, or (exit, stdout)."""
    asked = []

    def run_in(container, argv, **kw):
        asked.append(argv)
        code = codes[min(len(asked), len(codes)) - 1]
        if isinstance(code, BaseException):
            raise code
        code, out = code if isinstance(code, tuple) else (code, "")
        return SimpleNamespace(returncode=code, stdout=out)
    monkeypatch.setattr(workspace, "run_in", run_in)
    return asked


def test_a_server_arbor_did_not_start_in_the_container_cannot_be_told(monkeypatch):
    asked = _in_container(monkeypatch, 0)
    monkeypatch.setattr(claude_loop.server, "_started", {})
    assert claude_loop._container_server_alive(CONTAINER) is None and asked == []


@pytest.mark.parametrize("codes,alive", [
    ((0,), True),                     # the process the launch named is there
    (((0, "4242 (python3) S 1 4242"),), True),
    (((0, "4242 (python3) Z 1 4242"),) + (1,) * 20, False),   # a zombie (F4), and no server of any framework left
    (((0, "4242 (python3) Z 1 4242"), 1, 0), True),           # a zombie, but a server runs under another PID
    ((1, 1, 0), True),                # gone, but a framework's server runs under another PID (a launch that forks)
    ((1,) * 20, False),               # gone, and no server of any framework is left
    ((125, 0), None),                 # docker could not ask the container: nothing more is asked
    ((1, 2), None),                   # pgrep failed: nothing can be said
    ((RuntimeError("no docker"),), None),
    ((1, OSError("broken pipe")), None),
])
def test_a_container_server_is_dead_only_when_its_pid_and_every_framework_s_server_are_gone(monkeypatch, codes,
                                                                                              alive):
    monkeypatch.setattr(claude_loop.server, "_started", {("box", 8123): 4242})
    asked = _in_container(monkeypatch, *codes)
    assert claude_loop._container_server_alive(CONTAINER) is alive
    assert asked[0] == ["cat", "/proc/4242/stat"]
    if alive is False:
        patterns = [a[-1] for a in asked[1:]]
        assert patterns == [*claude_loop.frameworks.union("stop_patterns"),
                            *claude_loop.frameworks.union("post_grace_patterns")]


@pytest.mark.parametrize("state,alive", [("Z", False), ("S", True)])
def test_a_framework_process_left_as_a_zombie_is_not_a_running_server(monkeypatch, state, alive):
    """The launch's process gone, and the only match of the frameworks' patterns vLLM's EngineCore, renamed
    `VLLM::EngineCore`: as a zombie (it died unreaped, under `sleep infinity`) it matched by name, and a vLLM server
    that died at its start was still waited for until the cap (review of the F4 fix). A zombie match is dead; a live
    one runs."""
    monkeypatch.setattr(claude_loop.server, "_started", {("box", 8123): 4242})
    before = len(claude_loop.frameworks.union("stop_patterns"))
    asked = _in_container(monkeypatch, 1, *([1] * before), (0, "977\n"),
                          (0, f"977 (VLLM::EngineCore) {state} 1 977 977"), *([1] * 10))
    assert claude_loop._container_server_alive(CONTAINER) is alive
    assert asked[before + 1] == ["pgrep", "-f", "VLLM::"] and asked[before + 2] == ["cat", "/proc/977/stat"]


def test_a_host_server_is_read_by_the_process_in_its_pid_file(tmp_path, monkeypatch):
    config = {"mode": "component", "component": {"seconds": 0}, "docker_container": "@host",
              "session_root": str(tmp_path), "port": 8123}
    assert component.server_on_host(config)
    pid_file = component.server_paths(component.session_root(config))[0]
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    assert claude_loop._server_alive(config) is None, "no PID file: not known"
    pid_file.write_text("not a pid\n")
    assert claude_loop._server_alive(config) is None
    pid_file.write_text(f"{os.getpid()} 1700000000\n")
    assert claude_loop._server_alive(config) is True
    gone = subprocess.Popen(["true"])        # a pid that has exited and been reaped
    gone.wait()
    pid_file.write_text(f"{gone.pid}\n")
    assert claude_loop._server_alive(config) is False

    def denied(pid, sig):
        raise PermissionError
    monkeypatch.setattr(claude_loop.os, "kill", denied)
    assert claude_loop._server_alive(config) is True, "another user's live process"


@pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="a zombie is read from /proc")
def test_a_host_server_that_died_and_was_not_reaped_is_dead(tmp_path, monkeypatch):
    """A zombie still answers ``kill(pid, 0)``. On a host whose first process does not reap (a container whose first
    process is ``sleep infinity``), a server that died at its start stayed one, read as running, and was waited for
    its whole 240 s on a real card, where a dead server is seen within a few polls."""
    config = {"mode": "component", "component": {"seconds": 0}, "docker_container": "@host",
              "session_root": str(tmp_path), "port": 1}
    pid_file = component.server_paths(component.session_root(config))[0]
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    died = subprocess.Popen(["true"])                       # exits at once; not waited for: nothing reaps it
    try:
        state = ""
        for _ in range(500):
            state = claude_loop._proc_state(open(f"/proc/{died.pid}/stat").read())
            if state == "Z":
                break
            subprocess.run(["sleep", "0.01"])
        assert state == "Z", "the stand-in is a zombie"
        os.kill(died.pid, 0)                                # it still answers: what the check asked before
        pid_file.write_text(f"{died.pid}\n")
        assert claude_loop._server_alive(config) is False
        # So the wait for its health ends after two polls, not at its cap.
        clock = Clock(monkeypatch)
        monkeypatch.setattr(claude_loop.server, "_curl",
                            lambda config, args, timeout, **kw: SimpleNamespace(returncode=7))
        assert claude_loop._poll_healthy(config, 240) is False
        assert clock.slept == [claude_loop.WAIT_POLL_S], "one wait between the two polls that found it dead"
        # The evidence of a lost server says the same of it (``_server_lost``'s ``alive``): not "its PID still runs".
        monkeypatch.setattr(claude_loop.control, "_one_token", lambda config: 0)
        lost = claude_loop._server_lost(config, "@host", claude_loop._Results({"status": "failed", "error": "x"},
                                                                              {"passed": True}, "tput"))
        assert lost and lost["alive"] is False, lost
    finally:
        died.wait()
    assert claude_loop._server_alive(config) is False, "and reaped, it is gone"


@pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="a process's state is read from /proc")
def test_a_host_server_that_sleeps_is_alive(tmp_path):
    """A server waits most of its time (state S); only a zombie or a dead process (Z, X) is not running. The other
    live case of these tests is the test's own process, which is running (R) when it asks."""
    config = {"mode": "component", "component": {"seconds": 0}, "docker_container": "@host",
              "session_root": str(tmp_path), "port": 1}
    pid_file = component.server_paths(component.session_root(config))[0]
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    asleep = subprocess.Popen(["setsid", "sleep", "60"])          # as the launch: the leader of a group of its own
    try:
        state = ""
        for _ in range(500):
            state = claude_loop._proc_state(open(f"/proc/{asleep.pid}/stat").read())
            if state == "S":
                break
            subprocess.run(["sleep", "0.01"])
        assert state == "S", "the stand-in sleeps"
        pid_file.write_text(f"{asleep.pid}\n")
        assert claude_loop._server_alive(config) is True
        # After a stop it did not act on, it is the server that still runs: named as before.
        assert claude_loop._own_server_processes(config, "@host") == [f"{asleep.pid} (the server in {pid_file.name})"]
    finally:
        asleep.kill()
        asleep.wait()


@pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="a group's members are read from /proc")
def test_a_host_server_whose_leader_died_with_a_member_still_running_is_still_arbor_s(tmp_path):
    """Found in the review of this change. The process in the PID file has exited; a member of its group (an
    engine's child) still runs, holds the cards and does not act on SIGTERM. Arbor's stop signals the group and
    answers ``running``. The look that says whose the held cards are asked the leader alone: dead, so "no server of
    Arbor's runs", and the cards were booked as another process's (``node_busy``), where a server Arbor started did
    not stop (``server_stuck``: the run ends and a person is told). With a zombie read as dead that was so on a host
    that does not reap too; on one that reaps it always was. The group is asked now, as the stop asks it."""
    import shlex
    import signal
    from arbor.execute import preflight
    config = {"mode": "component", "component": {"seconds": 0}, "docker_container": "@host",
              "session_root": str(tmp_path), "port": 1}
    pid_file = component.server_paths(component.session_root(config))[0]
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    # as the launch: a leader of its own group that writes its PID; here it starts a member deaf to SIGTERM and exits
    leader = subprocess.Popen(["setsid", "bash", "-c", f"echo $$ > {shlex.quote(str(pid_file))}; "
                                                       "(trap '' TERM; exec sleep 120) & exit 0"])
    pgid = None
    try:
        state = ""
        for _ in range(500):
            state = claude_loop._proc_state(open(f"/proc/{leader.pid}/stat").read())
            if state == "Z":
                break
            subprocess.run(["sleep", "0.01"])
        pgid = int(pid_file.read_text())
        assert state == "Z" and pgid == leader.pid, "the leader is a zombie, and its PID is its group's"
        assert claude_loop._server_alive(config) is False and preflight.group_alive(pgid), "dead leader, live member"
        assert preflight.stop_own_server(pid_file, timeout=1)["status"] == "running" and pid_file.exists()
        ours = [f"{pgid} (the process group of the server in {pid_file.name}: its leader has exited, and a member "
                "of the group still runs)"]
        assert claude_loop._own_server_processes(config, "@host") == ours
        stuck = claude_loop._stuck(config, "@host", "card 0 holds 20 GB")
        assert stuck and claude_loop.STUCK_MARK in stuck and ours[0] in stuck
        leader.wait()                                       # a host that reaps its dead: the leader's PID is gone
        assert claude_loop._server_alive(config) is False
        assert claude_loop._own_server_processes(config, "@host") == ours, "the same on a host that reaps"
    finally:
        if pgid:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        leader.wait()
    for _ in range(500):
        if not preflight.group_alive(pgid):
            break
        subprocess.run(["sleep", "0.01"])
    assert claude_loop._own_server_processes(config, "@host") == [], "the group is gone: nothing of Arbor's runs"
    assert claude_loop._stuck(config, "@host", "card 0 holds 20 GB") is None


@pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="a process's state is read from /proc")
def test_a_host_server_whose_name_holds_a_byte_that_is_no_text_is_still_read(tmp_path):
    """/proc/<pid>/stat holds the command's name as the bytes it is. One that is not UTF-8 raised out of the read
    (UnicodeDecodeError is no OSError), and with it out of every wait that asks whether the server lives.

    The stand-in is a script of its own that waits on its input, not a copy of ``sleep``. Where the system's tools
    are one multi-call binary, a copy of ``sleep`` under another name is no ``sleep``: it says its usage and exits,
    a zombie whose name still holds the byte. The test then passed only while it asked before the copy had exited.
    So it also waits until the stand-in sleeps: one that exits is told by that line, not by a race."""
    config = {"mode": "component", "component": {"seconds": 0}, "docker_container": "@host",
              "session_root": str(tmp_path), "port": 1}
    pid_file = component.server_paths(component.session_root(config))[0]
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    named = os.fsencode(str(tmp_path)) + b"/srv\xff"
    with open(named, "wb") as script:
        script.write(b"#!/bin/sh\nread _\n")              # its name in /proc is the file's; it waits on its input
    os.chmod(named, 0o755)
    odd = subprocess.Popen([named], stdin=subprocess.PIPE)
    try:
        stat = b""
        for _ in range(500):
            stat = open(f"/proc/{odd.pid}/stat", "rb").read()
            if b"\xff" in stat and claude_loop._proc_state(stat.decode(errors="replace")) == "S":
                break
            subprocess.run(["sleep", "0.01"])
        assert b"srv\xff" in stat, "the stand-in's name holds the byte"
        assert claude_loop._proc_state(stat.decode(errors="replace")) == "S", "the stand-in waits: it has not exited"
        pid_file.write_text(f"{odd.pid}\n")
        assert claude_loop._server_alive(config) is True
    finally:
        odd.kill()
        odd.wait()
        odd.stdin.close()


def test_a_container_config_asks_the_container(monkeypatch):
    monkeypatch.setattr(claude_loop.server, "_container_server_alive", lambda config: "asked")
    assert claude_loop._server_alive(CONTAINER) == "asked"


# ── healthy within a bound ───────────────────────────────────────────────────────────────────────────────────────

def test_a_server_is_healthy_at_the_first_answer_and_polled_on_its_grid(monkeypatch):
    clock = Clock(monkeypatch)
    asked = _curl_answers(monkeypatch, 7, subprocess.TimeoutExpired("curl", 5), 0)
    monkeypatch.setattr(claude_loop.server, "_server_alive", lambda config: True)
    assert claude_loop._poll_healthy({**CONTAINER, "framework": "vllm"}, 600) is True
    assert asked[0] == ["-sf", "http://localhost:8123/health"] and len(asked) == 3
    assert clock.slept == [claude_loop.WAIT_POLL_S] * 2


def test_a_server_that_exited_is_not_waited_out(monkeypatch, capsys):
    clock = Clock(monkeypatch)
    _curl_answers(monkeypatch, 7)
    alive = iter([False, None, False, False])      # one unknown answer between resets the count
    monkeypatch.setattr(claude_loop.server, "_server_alive", lambda config: next(alive))
    monkeypatch.setattr(claude_loop.server, "_server_log_tail", lambda config, container: "OOM at load")
    assert claude_loop._poll_healthy(CONTAINER, 600) is False
    assert len(clock.slept) == 3, "gone twice in a row, after an unknown"
    err = capsys.readouterr().err
    assert "the server exited before it was healthy: not waiting out the 600 s cap; its log ends:\nOOM at load" in err


def test_a_server_that_never_answers_is_not_healthy_at_the_bound(monkeypatch):
    clock = Clock(monkeypatch)
    _curl_answers(monkeypatch, 7)
    monkeypatch.setattr(claude_loop.server, "_server_alive", lambda config: None)
    assert claude_loop._poll_healthy(CONTAINER, 35) is False
    assert clock.slept == [claude_loop.WAIT_POLL_S] * 4 and clock.now == 1040.0


# ── the cache, the counters ──────────────────────────────────────────────────────────────────────────────────────

def test_a_flush_is_asked_of_the_framework_s_endpoint_and_a_2xx_is_done(monkeypatch):
    Clock(monkeypatch)
    asked = _curl_answers(monkeypatch, "204")
    assert claude_loop._flush_cache({**CONTAINER, "framework": "vllm"}) is True
    assert asked[0][-3:] == ["-X", "POST", "http://localhost:8123/reset_prefix_cache"]
    asked = _curl_answers(monkeypatch, "200")
    assert claude_loop._flush_cache({**CONTAINER, "framework": "sglang"}) is True
    assert asked[0][-1] == "http://localhost:8123/flush_cache"


def test_a_flush_refused_while_busy_is_asked_again_until_its_bound(monkeypatch):
    clock = Clock(monkeypatch)
    asked = _curl_answers(monkeypatch, "400", "400", "200")
    assert claude_loop._flush_cache(CONTAINER) is True and len(asked) == 3 and clock.slept == [2, 2]
    clock = Clock(monkeypatch)
    asked = _curl_answers(monkeypatch, "400")
    assert claude_loop._flush_cache(CONTAINER) is False
    assert clock.now >= 1000 + claude_loop.FLUSH_WAIT_S and len(asked) == len(clock.slept) + 1


@pytest.mark.parametrize("answer", ["404", "500", "", subprocess.TimeoutExpired("curl", 10), OSError("no curl")])
def test_a_flush_with_no_endpoint_or_no_answer_is_not_done_and_not_asked_again(monkeypatch, answer):
    clock = Clock(monkeypatch)
    asked = _curl_answers(monkeypatch, answer)
    assert claude_loop._flush_cache(CONTAINER) is False and len(asked) == 1 and clock.slept == []


def test_a_framework_without_a_flush_endpoint_is_not_asked(monkeypatch):
    asked = _curl_answers(monkeypatch, "200")
    monkeypatch.setattr(claude_loop.frameworks, "get", lambda config: SimpleNamespace(flush_cache_path=""))
    assert claude_loop._flush_cache(CONTAINER) is False and asked == []


METRICS = """# HELP vllm:prompt_tokens_total Number of prefill tokens processed.
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{engine="0",model_name="m"} 1200.0
vllm:prompt_tokens_total{engine="1",model_name="m"} 34.5
vllm:prompt_tokens_total_created{engine="0"} 1.7e9
vllm:prompt_tokens_total 6
vllm:prompt_tokens_total{engine="2"} NaNish
vllm:generation_tokens_total{engine="0"} 999
"""


def test_the_served_prompt_tokens_are_the_counter_summed_over_its_label_sets(monkeypatch):
    asked = _curl_answers(monkeypatch, METRICS)
    assert claude_loop._served_prompt_tokens({**CONTAINER, "framework": "vllm"}) == 1240.5
    assert asked[0] == ["-s", "-f", "--max-time", "10", "http://localhost:8123/metrics"]


@pytest.mark.parametrize("answer", [22, "vllm:generation_tokens_total 5\n", subprocess.TimeoutExpired("curl", 15)])
def test_no_counter_read_is_none_not_zero(monkeypatch, answer):
    _curl_answers(monkeypatch, answer)
    assert claude_loop._served_prompt_tokens({**CONTAINER, "framework": "vllm"}) is None


def test_a_framework_without_the_counter_is_not_asked(monkeypatch):
    asked = _curl_answers(monkeypatch, METRICS)
    monkeypatch.setattr(claude_loop.frameworks, "get", lambda config: SimpleNamespace(prompt_tokens_metric=""))
    assert claude_loop._served_prompt_tokens(CONTAINER) is None and asked == []


# ── the wait's line ──────────────────────────────────────────────────────────────────────────────────────────────

def test_each_wait_leaves_one_line_with_the_boot_when_the_harness_started_the_server(tmp_path, monkeypatch):
    clock = Clock(monkeypatch, now=500.0)
    config = {"docker_container": "@host", "session_root": str(tmp_path), "port": 8123}
    (tmp_path / "session.json").write_text(json.dumps({"iteration": 6}))
    monkeypatch.setattr(claude_loop.server, "_LAUNCHED", {8123: 440.0})
    monkeypatch.setattr(claude_loop.server, "_WHAT", ["the root"])
    claude_loop._note_wait(config, began=470.0, timeout=600, healthy=True)
    claude_loop._note_wait(config, began=490.0, timeout=600, healthy=False)
    first, second = [json.loads(line) for line in (tmp_path / claude_loop.SERVER_STARTS).read_text().splitlines()]
    assert first == {"ts": 500.0, "what": "the root", "iteration": 6, "healthy": True, "waited_s": 30.0,
                     "boot_s": 60.0, "poll_s": claude_loop.WAIT_POLL_S, "bound_s": 600, "port": 8123}
    assert (second["what"], second["boot_s"], second["waited_s"], second["healthy"]) == (None, None, 10.0, False)
    assert claude_loop.server._LAUNCHED == {} and clock.now == 500.0      # the table this test put on the part


def test_a_wait_before_the_session_s_first_save_is_the_root_s_and_no_session_writes_nothing(tmp_path, monkeypatch):
    Clock(monkeypatch)
    config = {"docker_container": "@host", "session_root": str(tmp_path), "port": 8123}
    claude_loop._note_wait(config, began=990.0, timeout=60, healthy=True)
    assert json.loads((tmp_path / claude_loop.SERVER_STARTS).read_text())["iteration"] == 0
    claude_loop._note_wait({"port": 8123}, began=990.0, timeout=60, healthy=True)          # no session: nothing
    claude_loop._note_wait({**config, "session_root": str(tmp_path / "gone")}, 990.0, 60, True)
    assert len((tmp_path / claude_loop.SERVER_STARTS).read_text().splitlines()) == 1


def test_a_wait_s_line_never_raises(tmp_path, monkeypatch):
    def broken(config):
        raise RuntimeError("no session root")
    monkeypatch.setattr(claude_loop.component, "session_root", broken)
    claude_loop._note_wait({"session_root": str(tmp_path)}, began=0.0, timeout=60, healthy=True)
