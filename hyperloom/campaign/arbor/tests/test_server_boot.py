# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Standalone, every server Arbor starts itself waits the config's ``server_boot_s`` for health (600 s without one)."""
from __future__ import annotations

from pathlib import Path

import pytest

from arbor import component, master
from arbor.execute import kept
from arbor.policy import claude_loop
from arbor.state import CampaignState

BOOT = 1800


@pytest.fixture
def waits(monkeypatch):
    """Each health wait's timeout and each phase mark, with the server's start, stop and asks stubbed out."""
    seen = {"healthy": [], "phases": []}

    def wait_healthy(config, timeout=None):
        seen["healthy"].append(timeout)
        return seen.get("up", True)

    monkeypatch.setattr(claude_loop, "_wait_healthy", wait_healthy)
    monkeypatch.setattr(claude_loop.control, "_wait_healthy", wait_healthy)
    monkeypatch.setattr(claude_loop.restarts, "_wait_healthy", wait_healthy)
    monkeypatch.setattr(claude_loop, "_start_server", lambda cfg, *a, **k: 4242)
    monkeypatch.setattr(claude_loop.control, "_start_server", lambda cfg, *a, **k: 4242)
    monkeypatch.setattr(claude_loop.restarts, "_start_server", lambda cfg, *a, **k: 4242)
    monkeypatch.setattr(claude_loop, "_stop_server", lambda *a, **k: None)
    monkeypatch.setattr(claude_loop.control, "_stop_server", lambda *a, **k: None)
    monkeypatch.setattr(claude_loop.restarts, "_stop_server", lambda *a, **k: None)
    monkeypatch.setattr(component, "phase", lambda name, cap_s=None, **f: seen["phases"].append((name, cap_s)))
    return seen


def test_the_wait_is_the_config_s_server_boot_s_or_600():
    assert component.server_boot_s({}) == component.SERVER_BOOT_S == 600
    assert component.server_boot_s({"server_boot_s": BOOT}) == BOOT


@pytest.mark.parametrize("value", ["30m", -5, 0, True, 12.5, component.SERVER_BOOT_MAX_S + 1])
def test_a_server_boot_s_that_is_not_a_whole_number_from_1_to_the_bound_is_refused_when_the_config_loads(value):
    assert any("server_boot_s" in e for e in component.config_errors({"server_boot_s": value}))


@pytest.mark.parametrize("value", [1, BOOT, component.SERVER_BOOT_MAX_S])
def test_a_whole_server_boot_s_within_the_bound_is_not_refused(value):
    assert component.config_errors({"server_boot_s": value}) == []


def test_the_standalone_control_waits_the_config_s_server_boot_s(tmp_path: Path, monkeypatch, waits):
    monkeypatch.setattr(kept, "load", lambda session: {"workspace": "abc"})
    monkeypatch.setattr(kept, "note_invalid", lambda *a, **k: None)
    monkeypatch.setattr(kept, "restore", lambda *a, **k: [])
    monkeypatch.setattr(claude_loop.control, "_lease_held_after_stop", lambda *a, **k: "")
    monkeypatch.setattr(claude_loop.control, "_server_log_tail", lambda *a, **k: "")
    monkeypatch.setattr(claude_loop.control, "_asked", lambda config: [])
    config = {"docker_container": "c", "workspace_root": "/ws", "server_boot_s": BOOT}
    result, _, _ = claude_loop._control(claude_loop._Pass(CampaignState(), config, "c", tmp_path, 3),
                                        claude_loop._Proposed("a change", "B"), load=False)
    assert result == "pass"
    assert waits["healthy"] == [BOOT] and ("server", BOOT) in waits["phases"]


def test_the_standalone_root_baseline_waits_the_config_s_server_boot_s(tmp_path: Path, waits):
    from types import SimpleNamespace
    waits["up"] = False
    config = {"session_root": str(tmp_path), "docker_container": "@host", "bench_script": "/bench.sh",
              "server_boot_s": BOOT}
    campaign = SimpleNamespace(config=config, pack=SimpleNamespace(objective={"metric": "tput"}))
    CampaignState().save(tmp_path / "session.json")
    master._root_baseline(campaign, tmp_path / "session.json", None, tmp_path)
    assert waits["healthy"] == [BOOT] and ("server", BOOT) in waits["phases"]


# ── a server Arbor started in a container that dies before it is healthy ──────────────────────────────────────────

class _Container:
    """What ``docker exec`` answers in a container: which PIDs live, and which server processes pgrep finds."""

    def __init__(self, live=(), servers=False, broken=False):
        self.live, self.servers, self.broken, self.asked = set(live), servers, broken, []
        self.zombies: set = set()

    def run_in(self, container, argv, **kw):
        from types import SimpleNamespace
        self.asked.append(argv[0])
        if self.broken:
            return SimpleNamespace(returncode=125, stdout="", stderr="no such container")
        if argv[0] == "cat":                    # /proc/<pid>/stat: the command, in parentheses, then the state
            pid = int(argv[1].split("/")[2])
            if pid in self.zombies:
                return SimpleNamespace(returncode=0, stdout=f"{pid} (python3) Z 1 {pid} {pid} 0 -1")
            if pid in self.live:
                return SimpleNamespace(returncode=0, stdout=f"{pid} (sglang::sched (tp 0)) S 1 {pid} {pid} 0 -1")
            return SimpleNamespace(returncode=1, stdout="", stderr="No such file or directory")
        return SimpleNamespace(returncode=0 if self.servers else 1, stdout="")


@pytest.fixture
def box(monkeypatch):
    from arbor.execute import workspace
    monkeypatch.setattr(claude_loop.server, "_started", {})
    it = _Container()
    monkeypatch.setattr(workspace, "run_in", it.run_in)
    return it


CONTAINER = {"docker_container": "c", "port": 8001}


def test_a_server_arbor_started_in_a_container_is_alive_by_its_process_or_by_any_server_left_there(box):
    assert claude_loop._server_alive(CONTAINER) is None, "Arbor started none: the agent's server cannot be told"
    claude_loop._note_started(CONTAINER, 4242)
    box.live = {4242}
    assert claude_loop._server_alive(CONTAINER) is True and box.asked == ["cat"]
    box.live, box.servers = set(), True
    assert claude_loop._server_alive(CONTAINER) is True, "a launch that forked: the server runs under another PID"
    box.servers = False
    assert claude_loop._server_alive(CONTAINER) is False
    box.broken = True
    assert claude_loop._server_alive(CONTAINER) is None, "a container that cannot be asked says nothing"
    assert claude_loop._server_alive({**CONTAINER, "port": 9000}) is None, "another port's server is not this one"


def test_a_server_that_died_unreaped_is_dead_not_running(box):
    """A container whose first process does not reap (``sleep infinity`` without ``docker run --init``) keeps a
    server that died as a zombie: /proc still has it. Read as running, a server that died at its start was waited for
    until the boot cap."""
    claude_loop._note_started(CONTAINER, 4242)
    box.zombies = {4242}
    assert claude_loop._server_alive(CONTAINER) is False
    box.servers = True
    assert claude_loop._server_alive(CONTAINER) is True, "a server of the framework still runs there: alive"
    assert claude_loop._proc_state("4242 (sglang::sched (tp 0)) S 1 2") == "S"
    assert claude_loop._proc_state("4242 (a) b) Z 1") == "Z" and claude_loop._proc_state("") == ""


def test_a_server_that_dies_in_a_container_is_not_waited_out_and_a_stop_forgets_it(box, monkeypatch, capsys):
    import subprocess
    from types import SimpleNamespace

    from arbor.execute import preflight
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=7, stdout=b"", stderr=b""))
    monkeypatch.setattr(claude_loop.server, "_server_log_tail", lambda *a, **k: "ValueError: unknown attention backend")
    naps = []
    monkeypatch.setattr(claude_loop.time, "sleep", naps.append)
    claude_loop._note_started(CONTAINER, 4242)

    assert claude_loop._wait_healthy(CONTAINER, timeout=2700) is False

    assert len(naps) == 1, "two polls, not the 45 minutes of the cap"
    err = capsys.readouterr().err
    assert "the server exited before it was healthy" in err and "unknown attention backend" in err

    monkeypatch.setattr(preflight, "stop_server", lambda *a, **k: None)
    monkeypatch.setattr(claude_loop.server, "_end_server_turns", lambda: None)
    claude_loop._stop_server(CONTAINER, "c", [0])
    assert claude_loop._server_alive(CONTAINER) is None


def test_a_root_that_does_not_serve_keeps_its_log_and_is_not_waited_for_a_second_time(tmp_path: Path, waits,
                                                                                       monkeypatch, capsys):
    # A root that did not serve was waited for the whole server phase by its baseline, and then again by its
    # accuracy run on a fresh start of the same tree, with nothing of the failed start left to read.
    import time
    from types import SimpleNamespace

    from arbor.measure import accuracy
    from arbor.state import Policy
    waits["up"] = False
    monkeypatch.setattr(claude_loop, "_server_log_tail", lambda *a, **k: "ValueError: unknown attention backend")
    measured = []
    monkeypatch.setattr(accuracy, "measure_root",
                        lambda *a, **k: measured.append(1) or {"score": 0.9, "n": 10, "seconds": 1.0})
    monkeypatch.setattr(accuracy, "root_skip", lambda *a, **k: "")
    config = {"session_root": str(tmp_path), "docker_container": "@host", "bench_script": "/bench.sh",
              "server_boot_s": BOOT}
    campaign = SimpleNamespace(config=config, pack=SimpleNamespace(objective={"metric": "tput"}))
    CampaignState(policy=Policy(accuracy_gate=True)).save(tmp_path / "session.json")
    comp = SimpleNamespace(deadline=time.time() + 6 * 3600)

    master._root_baseline(campaign, tmp_path / "session.json", comp, tmp_path)
    master._root_accuracy(campaign, tmp_path / "session.json", comp)

    kept_log = tmp_path / "root_baseline" / master.UNSERVED_LOG
    assert kept_log.read_text() == "ValueError: unknown attention backend"
    assert waits["healthy"] == [BOOT] and measured == [], "one wait for the root, not two"
    out = capsys.readouterr().out
    assert "Root accuracy: not measured in this start: the root did not serve for its baseline" in out

    # The next start is another process: the kept log is an earlier start's, and the accuracy run goes ahead.
    monkeypatch.setattr(master.accuracy, "_PROCESS_STARTED", time.time() + 60)
    master._root_accuracy(campaign, tmp_path / "session.json", comp)
    assert measured == [1] and kept_log.exists(), "the log stays to be read"


def test_the_standalone_relaunch_after_a_bench_marks_the_server_phase_with_its_wait(tmp_path: Path, waits,
                                                                                     monkeypatch):
    first = iter([False, True])
    monkeypatch.setattr(claude_loop.restarts, "_wait_healthy",
                        lambda config, timeout=None: waits["healthy"].append(timeout) or next(first))
    config = {"docker_container": "c", "server_boot_s": BOOT}
    _, relaunched, why = claude_loop._after_bench(CampaignState(), config, "c", tmp_path, None)
    assert relaunched and why == ""
    assert waits["healthy"] == [claude_loop.AFTER_BENCH_HEALTH_S, BOOT] and ("server", BOOT) in waits["phases"]


def test_the_standalone_cold_cache_restart_waits_the_config_s_server_boot_s(monkeypatch, waits):
    monkeypatch.setattr(claude_loop.restarts, "_served_prompt_tokens", lambda config: None)
    monkeypatch.setattr(claude_loop.restarts, "_flush_cache", lambda config: False)
    monkeypatch.setattr(claude_loop.restarts, "_lease_held_after_stop", lambda *a, **k: "")
    mode, _ = claude_loop._cold_cache({"docker_container": "c", "server_boot_s": BOOT}, "c", None)
    assert mode == "restarted"
    assert waits["healthy"] == [BOOT] and ("server", BOOT) in waits["phases"]


def test_the_accuracy_check_s_server_waits_the_config_s_server_boot_s(tmp_path: Path, waits):
    from arbor.measure import accuracy
    asked = []
    server = accuracy.Server(lambda config: 4242, lambda config, wait: asked.append(wait) or False,
                             lambda config: None)
    why = accuracy._serve_and_measure({"server_boot_s": BOOT}, tmp_path, server, None, {})
    assert why == "the server did not become healthy"
    assert asked == [BOOT] and ("server", BOOT) in waits["phases"]


def test_the_switch_check_s_server_waits_the_config_s_server_boot_s(tmp_path: Path, waits):
    from arbor.measure import switches
    asked = []
    harness = switches.Harness(
        start=lambda config, env: 4242, healthy=lambda config, wait: asked.append(wait) or False,
        stop=lambda config: None, run=None, jit_files=lambda config: set(), read_log=lambda config: "")
    rec = switches.check({"server_boot_s": BOOT}, tmp_path, {"AITER_X": "1"}, switches.Rule(False, 0.01), harness)
    assert rec["verdict"] == "fail"
    assert asked == [BOOT] and ("server", BOOT) in waits["phases"]


def test_the_contract_names_the_key_with_the_bounds_the_config_check_holds():
    """A launcher finds `server_boot_s` among the keys it may set (arbor.host 2.37), with the default and the bound
    the code uses."""
    from arbor import interface

    said = interface.LAUNCHER_KEYS["server_boot_s"]
    assert str(component.SERVER_BOOT_S) in said and str(component.SERVER_BOOT_MAX_S) in said
    assert interface.contract()["config"]["top_level"]["server_boot_s"] == said
    for mode in ({}, {"mode": "component", "component": {}}):
        errors = component.config_errors({"server_boot_s": component.SERVER_BOOT_MAX_S + 1, **mode})
        assert any("server_boot_s" in e for e in errors), mode

