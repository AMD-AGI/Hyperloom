# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A host's run should fail fast and be measured fairly: a dead server is not waited on, JSON flags survive the launch,
the bench turn fits the pack's bench, iteration 1 has a bar, and the bench outlives the agent's command."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from arbor import component
# The part that reads a config: a stand-in for a name it reads is set there too, not on arbor.component alone.
from arbor.component_parts import config as config_part
from arbor.frameworks.base import quote_bare_json
from arbor.policy import claude_loop


def _comp(tmp_path: Path, **extra) -> dict:
    return {"mode": "component", "component": {"seconds": 3600, **extra}, "session_root": str(tmp_path),
            "port": 1}


# ── a server that died is not waited on ───────────────────────────────────────────────────────────────────────────────

def test_wait_healthy_stops_when_the_server_arbor_started_is_gone(tmp_path: Path, monkeypatch, capsys) -> None:
    config = _comp(tmp_path)
    pid_file, log = component.server_paths(component.session_root(config))
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    pid_file.write_text(f"{dead.pid}\n")
    log.write_text("starting\nValueError: invalid JSON for --attention-config\n")
    monkeypatch.setattr(claude_loop.server, "WAIT_POLL_S", 0.01)
    assert claude_loop._wait_healthy(config, timeout=60) is False
    err = capsys.readouterr().err
    assert "the server exited before it was healthy" in err and "invalid JSON for --attention-config" in err


def test_a_live_server_and_standalone_are_waited_on_as_before(tmp_path: Path, monkeypatch) -> None:
    config = _comp(tmp_path)
    pid_file = component.server_paths(component.session_root(config))[0]
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(f"{os.getpid()}\n")
    assert claude_loop._server_alive(config) is True
    assert claude_loop._server_alive({"port": 1}) is None, "standalone: cannot tell, keep waiting"
    pid_file.write_text("")
    assert claude_loop._server_alive(config) is None, "no PID yet: keep waiting"
    monkeypatch.setattr(claude_loop.server, "WAIT_POLL_S", 0.01)
    assert claude_loop._wait_healthy({"port": 1}, timeout=0.05) is False


# ── a bare JSON flag reaches the server whole ─────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("flags, want, found", [
    ('--attention-config {"backend":"x","use_fp8":true} --tp 4',
     """--attention-config '{"backend":"x","use_fp8":true}' --tp 4""", ['{"backend":"x","use_fp8":true}']),
    ('--compilation-config={"level":3} --x 1', """--compilation-config='{"level":3}' --x 1""", ['{"level":3}']),
    ("--cfg '{\"a\": 1}' --b [1,2]", "--cfg '{\"a\": 1}' --b '[1,2]'", ["[1,2]"]),
    ('--x "{\\"a\\":1}"', '--x "{\\"a\\":1}"', []),
    ("--tp 4 --name a{b}", "--tp 4 --name a{b}", []),
    ('--x {"a": 1, "b": [1, 2]} --y 2', """--x '{"a": 1, "b": [1, 2]}' --y 2""", ['{"a": 1, "b": [1, 2]}']),
    ("", "", []),
])
def test_bare_json_is_quoted_and_quoted_words_are_left(flags: str, want: str, found: list) -> None:
    assert quote_bare_json(flags) == (want, found)


def test_the_quoted_flag_survives_bash_as_one_word() -> None:
    flags, _ = quote_bare_json('--attention-config {"backend":"x","use_fp8":true}')
    out = subprocess.run(["bash", "-c", f"printf '%s\\n' {flags}"], capture_output=True, text=True).stdout
    assert out.splitlines() == ["--attention-config", '{"backend":"x","use_fp8":true}']


@pytest.mark.parametrize("framework", ["vllm", "sglang"])
@pytest.mark.parametrize("pid_file", [None, "/s/server/server.pid"])
def test_every_launch_quotes_a_bare_json_flag(framework: str, pid_file, capsys) -> None:
    """MB writes JSON flags compact and unquoted (`--attention-config {"a":"x","b":true}`): every launch, component or
    standalone, the restart shown to agents included, goes through launch_cmd and reaches the server whole."""
    from arbor import frameworks
    config = {"framework": framework, "model_path": "/m", "port": 1}
    bare = '{"indexer_kv_dtype":"nvfp4","indexer_decode_cp":true}'
    cmd = frameworks.get(config).launch_cmd(config, {}, f"--attention-config {bare} --tp 4",
                                            log_path="/s/server/server.log" if pid_file else None, pid_file=pid_file)
    assert f"--attention-config {bare} " not in cmd
    if pid_file is None:
        assert f"--attention-config '{bare}' --tp 4" in cmd
    else:   # one level deeper: the inner command is quoted again for `bash -c`
        import shlex
        words = shlex.split(cmd)
        assert words[:3] == ["setsid", "bash", "-c"]
        assert f"--attention-config '{bare}' --tp 4" in words[3]
    # Plain flags are untouched: arbor/tests/test_frameworks_parity.py pins those commands byte for byte.


# ── iteration 1 has a bar: the root is measured first ─────────────────────────────────────────────────────────────────

def _campaign(tmp_path: Path, measurement: dict | None = None, **cfg):
    from types import SimpleNamespace
    config = {"mode": "component", "component": {"seconds": 0, **cfg.pop("component", {})},
              "session_root": str(tmp_path / "s"), "docker_container": "@host", "port": 18000, **cfg}
    objective = {"metric": "tput", "direction": "max", "measurement": {"secondary_metric": "lat", **(measurement or {})}}
    return SimpleNamespace(config=config, pack=SimpleNamespace(objective=objective))


def _root(tmp_path: Path, campaign, monkeypatch):
    from arbor import master
    from arbor.state import CampaignState
    served = []
    monkeypatch.setattr(claude_loop, "_start_server", lambda cfg, *a, **k: served.append("start") or 4242)
    monkeypatch.setattr(claude_loop, "_wait_healthy", lambda cfg, timeout=600: True)
    monkeypatch.setattr(claude_loop, "_stop_server", lambda *a, **k: served.append("stop"))
    session = Path(campaign.config["session_root"])
    session.mkdir(parents=True, exist_ok=True)
    state_path = session / "session.json"
    if not state_path.exists():
        CampaignState().save(state_path)
    master._root_baseline(campaign, state_path, None, session)
    return CampaignState.load(state_path), served


def _bench(tmp_path: Path, body: str) -> str:
    script = tmp_path / "bench.sh"
    script.write_text("#!/usr/bin/env bash\n" + body + "\n")
    return str(script)


def test_the_root_is_benched_with_the_iterations_variables_and_becomes_the_bar(tmp_path: Path, monkeypatch) -> None:
    # The bench echoes what it was given: the iteration's defaults (CONCURRENCY 14), not run_bench's (64).
    bench = _bench(tmp_path, 'n=$(cat "$(dirname "$BENCH_OUTPUT")/../count" 2>/dev/null || echo 0); n=$((n+1)); '
                             'echo $n > "$(dirname "$BENCH_OUTPUT")/../count"; '
                             'echo "{\\"status\\":\\"ok\\",\\"tput\\":$((CONCURRENCY*100+n)),\\"lat\\":$PORT}" '
                             '> "$BENCH_OUTPUT"')
    campaign = _campaign(tmp_path, {"bench_repeats": 2}, bench_script=bench)
    state, served = _root(tmp_path, campaign, monkeypatch)
    assert state.baseline == state.best_metric == (1401 + 1402) / 2
    assert state.baseline_secondary == 18000 and state.secondary_name == "lat"
    assert state.lessons[0]["decision"] == "BASELINE"
    assert state.iteration_notes["root_baseline"]["runs"] == [1401, 1402]
    assert served[0] == "stop" and served[-1] == "stop", "a clean start, and nothing left serving"


def test_a_root_bench_that_wrote_an_error_and_no_status_is_not_the_bar(tmp_path: Path, monkeypatch, capsys) -> None:
    """R8: the root's reading is the bar every iteration is judged by; an errored bench's number is not one."""
    bench = _bench(tmp_path, 'echo \'{"tput": 1401, "error": "client crashed after 3 of 640"}\' > "$BENCH_OUTPUT"')
    state, served = _root(tmp_path, _campaign(tmp_path, bench_script=bench), monkeypatch)
    assert state.baseline is None and state.best_metric is None
    assert "Root baseline: not measured (client crashed after 3 of 640)" in capsys.readouterr().out
    assert served[-1] == "stop"


def test_the_hosts_bench_is_read_by_bench_read(tmp_path: Path, monkeypatch) -> None:
    host = ("python3 -c \"import json,sys,pathlib; pathlib.Path(sys.argv[1]).mkdir(parents=True, exist_ok=True); "
            "json.dump({'m': {'t': 49693.0, 'l': 2.5}}, open(sys.argv[1] + '/report.json', 'w'))\" {out}")
    read = {"file": "report.json", "keys": {"tput": "m.t", "lat": "m.l"}}
    campaign = _campaign(tmp_path, component={"bench_command": host, "bench_read": read})
    state, _ = _root(tmp_path, campaign, monkeypatch)
    assert state.baseline == 49693.0 and state.baseline_secondary == 2.5


def test_the_root_is_not_measured_where_it_cannot_or_need_not_be(tmp_path: Path, monkeypatch, capsys) -> None:
    from arbor.state import CampaignState
    no_read = _campaign(tmp_path, component={"bench_command": "true {out} {port}"}, bench_script="unused")
    state, served = _root(tmp_path, no_read, monkeypatch)
    assert state.baseline is None and served == []
    assert "comes without bench_read" in capsys.readouterr().out

    seeded = _campaign(tmp_path / "b", bench_script="unused")
    Path(seeded.config["session_root"]).mkdir(parents=True)
    st = CampaignState()
    st.record_baseline(7.0)
    st.save(Path(seeded.config["session_root"]) / "session.json")
    state, served = _root(tmp_path, seeded, monkeypatch)
    assert state.baseline == 7.0 and served == [], "a host's baseline_record (or a resume) seeded it already"

    mapping = _campaign(tmp_path / "c", component={"stop_at": "map"}, bench_script="unused")
    assert _root(tmp_path, mapping, monkeypatch)[1] == [], "a dossier pass measures nothing"


def test_a_root_that_was_not_measured_says_the_kernel_lane_waits_when_the_lane_is_on(tmp_path: Path, monkeypatch,
                                                                                        capsys) -> None:
    # No stretch starts while the session has no bar (arbor/stretch.py ``has_bar``). The start's own line on the lane
    # is printed before the root is measured, so the line that says the root was not measured carries it.
    waits = "iteration 1's measurement is the bar; the kernel lane waits for that measurement"
    off = _campaign(tmp_path / "off", component={"bench_command": "true {out} {port}"}, bench_script="unused")
    assert _root(tmp_path, off, monkeypatch)[0].baseline is None
    out = capsys.readouterr().out
    assert "iteration 1's measurement is the bar" in out and "kernel lane" not in out

    on = _campaign(tmp_path / "on", component={"bench_command": "true {out} {port}"}, bench_script="unused",
                   policy={"kernel_lane": "turns"})
    assert _root(tmp_path, on, monkeypatch)[0].baseline is None
    assert waits in capsys.readouterr().out

    # A root that did not serve: the same half sentence.
    unserved = _campaign(tmp_path / "unserved", bench_script="unused", policy={"kernel_lane": "turns"})
    from arbor import master
    monkeypatch.setattr(master.baseline, "_keep_unserved_log", lambda *a, **k: None)
    session = Path(unserved.config["session_root"])
    session.mkdir(parents=True)
    from arbor.state import CampaignState
    CampaignState().save(session / "session.json")
    monkeypatch.setattr(claude_loop, "_start_server", lambda cfg, *a, **k: None)
    monkeypatch.setattr(claude_loop, "_wait_healthy", lambda cfg, timeout=600: False)
    monkeypatch.setattr(claude_loop, "_stop_server", lambda *a, **k: None)
    master._root_baseline(unserved, session / "session.json", None, session)
    assert "the root did not serve; " + waits in capsys.readouterr().out


def test_a_root_whose_bench_divides_by_another_gpu_count_is_not_the_bar(tmp_path: Path, monkeypatch, capsys) -> None:
    # The root's figure is the bar every reading is held to: divided by another GPU count than its launch serves
    # on, it is a bar on another scale.
    bench = _bench(tmp_path, 'echo "{\\"status\\":\\"ok\\",\\"tput\\":1400,\\"tp\\":4}" > "$BENCH_OUTPUT"')
    off = _campaign(tmp_path / "off", bench_script=bench, server_flags="--tensor-parallel-size 8")
    state, served = _root(tmp_path, off, monkeypatch)
    assert state.baseline is None and served[-1] == "stop"
    assert "the bench divided by TP 4 and the server ran TP 8" in capsys.readouterr().out
    same = _campaign(tmp_path / "same", bench_script=bench, server_flags="--tensor-parallel-size 4")
    state, _ = _root(tmp_path, same, monkeypatch)
    assert state.baseline == 1400.0


def test_a_root_whose_config_tells_the_bench_another_layout_is_not_served_for_a_bar(tmp_path: Path, monkeypatch,
                                                                                     capsys) -> None:
    # The same hold as an iteration's, before the root is served: a bench told 4 cards under a launch of 8 would set
    # a bar at twice the root's figure per GPU.
    bench = _bench(tmp_path, 'echo "{\\"status\\":\\"ok\\",\\"tput\\":1400}" > "$BENCH_OUTPUT"')
    serves_8 = "--tensor-parallel-size 4 --data-parallel-size 2"
    off = _campaign(tmp_path / "off", framework="vllm", bench_script=bench, server_flags=serves_8,
                    server_env={"GPU_COUNT": "4"})
    state, served = _root(tmp_path, off, monkeypatch)
    assert state.baseline is None and served == [], "not served: the config alone says it"
    said = capsys.readouterr().out
    assert ("Root baseline: not measured (the bench would be told GPU_COUNT 4 where the server serves 8 "
            "(the launch's flags)") in said
    assert "The campaign's own config tells the bench this under its own launch" in said, "the person is asked"
    same = _campaign(tmp_path / "same", framework="vllm", bench_script=bench, server_flags=serves_8,
                     server_env={"GPU_COUNT": "8"})
    state, _ = _root(tmp_path, same, monkeypatch)
    assert state.baseline == 1400.0
    # The host's own bench command is told nothing by Arbor: nothing to hold.
    host = ("python3 -c \"import json,sys,pathlib; pathlib.Path(sys.argv[1]).mkdir(parents=True, exist_ok=True); "
            "json.dump({'m': {'t': 700.0}}, open(sys.argv[1] + '/report.json', 'w'))\" {out}")
    read = {"file": "report.json", "keys": {"tput": "m.t"}}
    hosted = _campaign(tmp_path / "host", framework="vllm", server_flags=serves_8, server_env={"GPU_COUNT": "4"},
                       component={"bench_command": host, "bench_read": read})
    assert _root(tmp_path, hosted, monkeypatch)[0].baseline == 700.0


def test_a_bench_past_its_cap_is_stopped_with_its_children(tmp_path: Path, monkeypatch, capsys) -> None:
    marker = tmp_path / "child.pid"
    bench = _bench(tmp_path, f"sleep 30 & echo $! > {marker}; wait")
    campaign = _campaign(tmp_path, bench_script=bench, component={"phase_minutes": {"bench": 0.02}})
    state, served = _root(tmp_path, campaign, monkeypatch)
    assert state.baseline is None and served[-1] == "stop"
    assert "ran past its" in capsys.readouterr().out
    import time
    pid = int(marker.read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the bench's child outlived its cap")


def test_an_inline_baseline_record_seeds_the_bar(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from arbor import master
    from arbor.state import CampaignState
    state_path = tmp_path / "session.json"
    CampaignState().save(state_path)
    campaign = SimpleNamespace(config={"baseline_record": {"mean": 49693.0}},
                               pack=SimpleNamespace(objective={"metric": "tput", "measurement": {}}))
    master._seed_baseline(state_path, campaign, "max")
    assert CampaignState.load(state_path).baseline == 49693.0


# ── the bench outlives the agent's command ─────────────────────────────────────────────────────────────────────────────

def test_the_detached_bench_outlives_its_starter_and_the_harness_stops_a_leftover(tmp_path: Path) -> None:
    import time
    it = tmp_path / "iter_1"
    it.mkdir()
    out = it / "bench_output.json"
    run_block = (f"1. Run the bench:\n   ```bash\n   echo start\n   sleep 1; echo '{{\"tput\": 1}}' > {out}\n   ```\n"
                 f"   then:\n   ```bash\n   sleep 30\n   ```\n")
    step = claude_loop._detach_bench(it, run_block)
    line = step.split("```bash\n   ", 1)[1].split("\n", 1)[0]
    assert line.startswith("setsid nohup bash ") and line.endswith("< /dev/null &")
    # The agent's shell runs the line and exits at once, as a command the CLI ends would.
    subprocess.run(["bash", "-c", line], timeout=10)
    for _ in range(100):
        if out.exists():
            break
        time.sleep(0.1)
    assert out.read_text().strip() == '{"tput": 1}', "the bench ran on after its starter ended"
    assert "start" in (it / "bench.log").read_text()
    pid = int((it / "bench.pid").read_text())
    os.kill(pid, 0)                                   # still in its `sleep 30`
    claude_loop._stop_detached_bench(it)
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("a leftover bench outlived its turn")
    claude_loop._stop_detached_bench(it)             # gone already: nothing to do
    claude_loop._stop_detached_bench(tmp_path)        # no PID file: nothing to do


# ── the bench turn leaves Arbor's own server; the checks after the bench find one ──────────────────────────────────

def _tagged(env_tag: str, argv: list[str]) -> subprocess.Popen:
    from arbor.execute import turns
    return subprocess.Popen(argv, env={**os.environ, turns.TURN_ENV: env_tag}, start_new_session=False)


def test_the_bench_turn_spares_arbors_own_server_and_stops_the_rest(tmp_path: Path, monkeypatch) -> None:
    import time
    from arbor.execute import turns
    pid_file = tmp_path / "server.pid"
    tag = turns.new_tag("bench")
    # A server restarted by the bench agent, as the harness launches one: its own group, its PID in the file.
    server = _tagged(tag, ["setsid", "bash", "-c", f"echo $$ > {pid_file}; exec sleep 60"])
    replay = _tagged(tag, ["sleep", "60"])                       # the bench's own client
    for _ in range(50):
        if pid_file.exists() and pid_file.read_text().strip():
            break
        time.sleep(0.05)
    monkeypatch.setattr(turns, "SERVER_GROUP_FILE", pid_file)
    try:
        assert turns.server_group() == int(pid_file.read_text())
        stopped, running = turns.end_turn(tag, "bench", grace=5)
        assert replay.pid in stopped and server.pid not in stopped and running == []
        assert server.poll() is None, "the server the bench measured still serves"
        stopped, _ = turns.end_turn(tag, "agent", grace=5)       # any other turn stops it, as before
        assert server.pid in stopped
    finally:
        for p in (server, replay):
            p.kill()
            p.wait()


def test_the_bench_turns_sweep_leaves_the_detached_bench_to_the_harness(tmp_path: Path, monkeypatch) -> None:
    """The detached bench carries its turn's tag. Stopped with the turn, a replay whose agent ended its turn early was
    cut off half way; left to the harness, it is waited for, and stopped once that wait is over."""
    import time
    from arbor.execute import turns

    def pair(it: Path, tag: str):
        it.mkdir()
        # The script runs one client in its own group and one, under `timeout`, in a group of the client's own.
        bench = _tagged(tag, ["setsid", "bash", "-c",
                              f"echo $$ > {it / 'bench.pid'}; sleep 60 & timeout 60 sleep 61; wait"])
        stray = _tagged(tag, ["sleep", "60"])                    # anything else the bench turn started
        for _ in range(100):
            if (it / "bench.pid").exists() and (it / "bench.pid").read_text().strip() \
                    and len(turns.bench_pids(int((it / "bench.pid").read_text()))) >= 4:
                break
            time.sleep(0.05)
        return bench, stray

    for label in ("bench", "agent"):
        it, tag = tmp_path / f"iter_{label}", turns.new_tag(label)
        bench, stray = pair(it, tag)
        monkeypatch.setattr(turns, "BENCH_PID_FILE", it / "bench.pid" if label == "bench" else None)
        try:
            pid = claude_loop._detached_bench_pid(it)
            assert pid == int((it / "bench.pid").read_text())
            tree = turns.bench_pids(pid)
            apart = [p for p in tree if os.getpgid(p) != pid]
            assert len(tree) == 4 and len(apart) == 2, "the script and its client; `timeout` and its client, apart"
            stopped, running = turns.end_turn(tag, label, grace=5)
            assert stray.pid in stopped and running == []
            if label == "bench":
                assert not set(tree) & set(stopped), "neither the script nor a client, in its group or out of it"
                assert turns.bench_pids(pid) == tree
                assert claude_loop._detached_bench_pid(it) == pid, "the bench runs on, for the harness to wait for"
                claude_loop._stop_detached_bench(it)             # the harness's stop: the whole tree, waited for
            else:
                # Any other turn stops what it started, as before: the script, and nothing of its tree runs on. Not
                # every pid is in `stopped`: `timeout` hands its SIGTERM to its client and reaps it, and a client gone
                # before the sweep reaches it is not signalled again (seen on a busy CI runner).
                assert pid in stopped, "any other turn stops what it started, as before"
                assert not [p for p in tree if turns._running(p)], "nothing of the bench runs on"
            bench.wait(timeout=10)
            assert claude_loop._detached_bench_pid(it) is None
            assert not [p for p in tree if turns._running(p)], "no client is left to load the next server"
        finally:
            for p in (bench, stray):
                p.kill()
                p.wait()


def test_stopping_the_detached_bench_reaches_the_script_inside_the_container(tmp_path: Path, monkeypatch) -> None:
    """Standalone, the bench script runs inside the container: the death of its `docker exec` client on this host does
    not stop it, so the harness's stop asks the container too, even when the client is already gone."""
    import subprocess as sp
    from arbor.execute import turns
    t0 = "Sat Nov  8 01:00:00 2026"
    procs = {1: (0, "sleep infinity"), 70: (1, "bash /packs/x/validator/bench.sh"), 71: (70, "python bench_client.py"),
             80: (1, "vllm serve /m")}
    kills: list[list[str]] = []

    def docker(container, argv, timeout=60):
        assert container == "c"
        if argv[0] == "kill":
            kills.append(argv[2:])
            for pid in argv[2:]:
                procs.pop(int(pid), None)
            return sp.CompletedProcess(argv, 0, "", "")
        return sp.CompletedProcess(argv, 0, "".join(f"{p} {pp} S {t0} {cmd}\n" for p, (pp, cmd) in procs.items()), "")

    monkeypatch.setattr(turns, "_docker", docker)
    monkeypatch.setattr(turns.time, "sleep", lambda s: None)
    monkeypatch.setattr(turns, "BENCH_PATTERN", "bash /packs/x/validator/bench.sh")
    it = tmp_path / "iter_1"
    it.mkdir()                                                   # no bench.pid: the client on this host is gone
    monkeypatch.setattr(turns, "CONTAINER", None)                # component mode, or a host workspace: no docker
    claude_loop._stop_detached_bench(it)
    assert not kills and sorted(procs) == [1, 70, 71, 80]
    monkeypatch.setattr(turns, "CONTAINER", "c")
    claude_loop._stop_detached_bench(it)
    assert kills == [["70"], ["71"]], "the script, then the client it left behind"
    assert sorted(procs) == [1, 80], "the server and the container's own processes stay"


def test_inside_a_container_the_server_tree_is_spared() -> None:
    from arbor.execute import turns
    new = {10: (1, "bash -c nohup vllm serve /m"), 11: (10, "/usr/bin/python3 /usr/local/bin/vllm serve /m --tp 4"),
           12: (11, "python3 -c from multiprocessing.spawn import spawn_main"), 20: (1, "bash bench.sh"),
           21: (20, "python3 -m aiperf profile")}
    assert turns.server_tree(new, "[v]llm serve") == {10, 11, 12}
    assert turns.server_tree(new, None) == set()
    assert turns.server_tree({5: (1, "python3 -m sglang.launch_server --x")}, "[s]glang.launch_server") == {5}


def _after(monkeypatch, *, reads: list, healthy: list, relaunch: bool = True, comp: bool = True):
    calls = {"relaunch": 0, "start": 0}
    monkeypatch.setattr(claude_loop.restarts, "_arm_check", lambda *a, **k: reads.pop(0))
    monkeypatch.setattr(claude_loop.restarts, "_wait_healthy", lambda *a, **k: healthy.pop(0))

    def relaunched(cfg):
        calls["relaunch"] += 1
        return relaunch
    monkeypatch.setattr(claude_loop.restarts, "_relaunch_own_server", relaunched)
    monkeypatch.setattr(claude_loop.restarts, "_stop_server", lambda *a, **k: None)
    monkeypatch.setattr(claude_loop.restarts, "_start_server", lambda *a, **k: calls.__setitem__("start", 1) or 99)
    config = {"mode": "component"} if comp else {}
    monkeypatch.setattr(component, "is_component", lambda c: bool(c.get("mode")))
    # `_after_bench` asks `server_on_host`, which lives in the part and reads the name there.
    monkeypatch.setattr(config_part, "is_component", lambda c: bool(c.get("mode")))
    return config, calls


def test_after_the_bench_a_healthy_unrestarted_server_is_left_as_it_is(monkeypatch) -> None:
    first = {"status": "ok", "pid": 7}
    config, calls = _after(monkeypatch, reads=[{"status": "ok", "pid": 7}], healthy=[True])
    arm, relaunched, why = claude_loop._after_bench(None, config, "@host", "it", first)
    assert (arm["pid"], relaunched, why) == (7, False, "") and calls["relaunch"] == 0


def test_a_restarted_server_that_is_not_the_arm_is_not_measured(monkeypatch) -> None:
    first = {"status": "ok", "pid": 7}
    later = {"status": "mismatch", "pid": 8, "reason": "flag --max-num-seqs 64 (live 32)"}
    config, _ = _after(monkeypatch, reads=[later], healthy=[True])
    arm, _, why = claude_loop._after_bench(None, config, "@host", "it", first)
    assert why.startswith("the bench turn restarted the server, and the restarted server is not the arm")
    assert "--max-num-seqs 64 (live 32)" in why
    # A mismatch that was there before the bench is the arm-check policy's to judge, as before.
    config, _ = _after(monkeypatch, reads=[dict(later)], healthy=[True])
    assert claude_loop._after_bench(None, config, "@host", "it", {"status": "mismatch", "pid": 7})[2] == ""
    # A restart that is still the arm is fine, and its read is kept.
    config, _ = _after(monkeypatch, reads=[{"status": "ok", "pid": 8}], healthy=[True])
    assert claude_loop._after_bench(None, config, "@host", "it", first)[:2] == ({"status": "ok", "pid": 8}, False)


def test_a_server_gone_after_the_bench_is_relaunched_or_the_iteration_not_measured(monkeypatch) -> None:
    first = {"status": "ok", "pid": 7}
    config, calls = _after(monkeypatch, reads=[{"status": "unknown"}], healthy=[False])
    arm, relaunched, why = claude_loop._after_bench(None, config, "@host", "it", first)
    assert (arm, relaunched, why) == (first, True, "") and calls["relaunch"] == 1
    config, calls = _after(monkeypatch, reads=[{"status": "unknown"}], healthy=[False], relaunch=False)
    assert claude_loop._after_bench(None, config, "@host", "it", first)[2] == (
        "the server was gone after the bench and did not come back for the checks after it")
    # Standalone: stopped and started again from the live config.
    config, calls = _after(monkeypatch, reads=[{"status": "unknown"}], healthy=[False, True], comp=False)
    assert claude_loop._after_bench(None, config, "c", "it", first)[1:] == (True, "") and calls["start"] == 1
    # arm_check off: nothing to read, the health check still runs.
    config, calls = _after(monkeypatch, reads=[], healthy=[True])
    assert claude_loop._after_bench(None, config, "@host", "it", None) == (None, False, "")
