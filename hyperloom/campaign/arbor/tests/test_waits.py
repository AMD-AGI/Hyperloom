# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The waits a server turn and a bench turn run (arbor/policy/waits.py): scripts the harness writes, run for real
here. Each says one word and then DONE."""

from __future__ import annotations

import http.server
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from arbor.policy import waits


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run(tmp_path: Path, name: str, text: str, timeout: float = 30, env: dict | None = None) -> list[str]:
    script = waits.write(tmp_path, name, text)
    assert os.access(script, os.X_OK) and script.read_text().startswith("#!/bin/bash")
    out = subprocess.run(["bash", str(script)], capture_output=True, text=True, timeout=timeout, env=env)
    assert out.returncode == 0, out.stderr
    return out.stdout.split()


def _sleeper() -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])


class _Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # the handler's own name
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()

    def log_message(self, *a):
        pass


def test_the_server_s_wait_says_healthy_when_the_endpoint_answers(tmp_path):
    port = _free_port()
    server = http.server.HTTPServer(("127.0.0.1", port), _Health)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        said = _run(tmp_path, waits.SERVER, waits.server_script(port, pace=waits.Pace(every_s=0.2)))
    finally:
        server.shutdown()
    assert said == [waits.HEALTHY, waits.DONE]


def test_the_server_s_wait_says_exited_when_its_process_is_gone_and_timeout_at_its_bound(tmp_path):
    """The process and the endpoint say what is so. The script reads no log: a traceback printed at every start
    was taken for a crash, and a turn then fixed a server that was coming up."""
    port, pid = _free_port(), tmp_path / "server.pid"
    proc = _sleeper()
    pid.write_text(f"{proc.pid}\n")
    text = waits.server_script(
        port, process=waits.Process(pid_file=pid), pace=waits.Pace(bound_s=30, every_s=0.2, grace_s=0)
    )
    threading.Timer(1.0, lambda: (proc.terminate(), proc.wait())).start()
    t0 = time.monotonic()
    assert _run(tmp_path, waits.SERVER, text) == [waits.EXITED, waits.DONE]
    assert 0.8 < time.monotonic() - t0 < 15, "it waited while the process lived, and ended when it was gone"
    proc.wait()
    # Alive and never healthy: the bound.
    proc = _sleeper()
    pid.write_text(f"{proc.pid}\n")
    try:
        said = _run(
            tmp_path,
            waits.SERVER,
            waits.server_script(
                port, process=waits.Process(pid_file=pid), pace=waits.Pace(bound_s=1, every_s=0.2, grace_s=0)
            ),
        )
    finally:
        proc.terminate()
        proc.wait()
    assert said == [waits.TIMEOUT, waits.DONE]
    # A launch needs a moment to be there: within the grace a missing PID file is not an exit.
    (tmp_path / "none.pid").unlink(missing_ok=True)
    said = _run(
        tmp_path,
        waits.SERVER,
        waits.server_script(
            port,
            process=waits.Process(pid_file=tmp_path / "none.pid"),
            pace=waits.Pace(bound_s=1, every_s=0.2, grace_s=60),
        ),
    )
    assert said == [waits.TIMEOUT, waits.DONE]
    assert "Traceback" not in text and "grep" not in text, "no log is read"


def test_the_server_s_wait_names_the_container_and_the_framework_s_process(tmp_path):
    text = waits.server_script(8006, process=waits.Process(container="bench_a", pattern="[v]llm serve"))
    assert "timeout 30 docker exec bench_a curl -sf -m 5 http://localhost:8006/health" in text
    assert "timeout 30 docker exec bench_a pgrep -f '[v]llm serve'" in text
    host = waits.server_script(8006, process=waits.Process(pattern="[v]llm serve"))
    assert "docker exec" not in host and "pgrep -f '[v]llm serve'" in host
    # With no process to name, the endpoint and the bound alone.
    bare = waits.server_script(8006)
    assert "pgrep" not in bare and "kill -0" not in bare and f"echo {waits.EXITED}" not in bare
    # The framework's own health path.
    assert "http://localhost:8006/v1/ready " in waits.server_script(8006, health_path="/v1/ready")


def test_a_look_that_hangs_does_not_hold_the_script_past_its_bound(tmp_path):
    """A port that accepts and never answers: `curl` with no time limit of its own waited on it, and the bound,
    read between looks, was never reached."""
    with socket.socket() as mute:
        mute.bind(("127.0.0.1", 0))
        mute.listen(1)
        t0 = time.monotonic()
        script = waits.server_script(mute.getsockname()[1], pace=waits.Pace(bound_s=2, every_s=0.2))
        said = _run(tmp_path, waits.SERVER, script, timeout=40)
    assert said == [waits.TIMEOUT, waits.DONE] and time.monotonic() - t0 < 25


def test_only_a_process_twice_not_there_is_gone(tmp_path):
    """The harness's own poll needs two looks, and so does the script. A look that failed (a `docker exec` that
    could not run, a `pgrep` that broke) says nothing about the server: only "no such process" counts."""
    tools = tmp_path / "bin"
    tools.mkdir()
    looks = tmp_path / "looks"

    def pgrep(body: str) -> dict:
        (tools / "pgrep").write_text(f"#!/bin/bash\necho x >> {looks}\n{body}\n")
        (tools / "pgrep").chmod(0o755)
        looks.write_text("")
        return {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}"}

    port = _free_port()
    text = waits.server_script(
        port, process=waits.Process(pattern="[n]o such server"), pace=waits.Pace(bound_s=2, every_s=0.2, grace_s=0)
    )
    # Every look fails: never an exit.
    assert _run(tmp_path, waits.SERVER, text, env=pgrep("exit 3")) == [waits.TIMEOUT, waits.DONE]
    # Not there, at every look: gone at the second.
    assert _run(tmp_path, waits.SERVER, text, env=pgrep("exit 1")) == [waits.EXITED, waits.DONE]
    assert len(looks.read_text().split()) == waits.GONE_LOOKS
    # Not there once and there again: the count starts again, so one such look is no exit.
    once = f'[ "$(wc -l < {looks})" -eq 2 ] && exit 1; exit 0'
    assert _run(tmp_path, waits.SERVER, text, env=pgrep(once)) == [waits.TIMEOUT, waits.DONE]


def test_the_bench_s_wait_says_written_ended_or_timeout(tmp_path):
    out, pid = tmp_path / "bench_output.json", tmp_path / "bench.pid"
    proc = _sleeper()
    pid.write_text(f"{proc.pid}\n")
    try:
        threading.Timer(0.8, lambda: out.write_text('{"tput": 1}')).start()
        assert _run(tmp_path, waits.BENCH, waits.bench_script(out, pid, every_s=0.2)) == [waits.WRITTEN, waits.DONE]
        out.unlink()
        assert _run(tmp_path, waits.BENCH, waits.bench_script(out, pid, every_s=0.2, bound_s=1)) == [
            waits.TIMEOUT,
            waits.DONE,
        ]
    finally:
        proc.terminate()
        proc.wait()
    assert _run(tmp_path, waits.BENCH, waits.bench_script(out, pid, every_s=0.2)) == [waits.ENDED, waits.DONE], (
        "the bench's process is gone and it wrote nothing"
    )
    # The host's command whose result the turn reads itself: the process alone.
    assert _run(tmp_path, waits.BENCH, waits.bench_script(None, pid, every_s=0.2)) == [waits.ENDED, waits.DONE]


def test_the_prompt_s_lines_give_one_background_call_and_no_monitor_command(tmp_path):
    """In a headless turn the Monitor tool answers "This command requires approval" to anything it cannot check
    as read-only, a script included; a Bash call in the background runs, and the turn is told when it ends."""
    path = waits.write(tmp_path, waits.SERVER, waits.server_script(8006))
    said = waits.says(path, "`HEALTHY`, `EXITED` or `TIMEOUT`", "startup")
    assert f"bash {path}" in said and "run_in_background: true" in said and "ONE **Bash** call" in said
    assert "Wait this way and no other, and start it once" in said and "`DONE`" in said
    assert "until " not in said and "$(" not in said, "nothing for the turn to type but the one line"
    # A server turn that starts the server again waits again: once for each start.
    again = waits.says(path, "`HEALTHY`", "startup", "start it once for each start of the server")
    assert "and start it once for each start of the server. The Monitor tool" in again


def test_a_wait_s_word_leaves_its_turn_time_to_act(monkeypatch):
    """The bound was the turn's whole cap, so TIMEOUT came as the turn was ended, and the prompt's advice for it
    could not be followed. The wait ends a margin before the turn, and the advice is to report, not to wait again."""
    from arbor import component
    from arbor.policy import claude_loop

    left = {"s": 3600.0}
    monkeypatch.setattr(component, "turn_seconds", lambda config, phase, floor_minutes=None: left["s"])
    assert claude_loop._wait_bound({}, "server") == 3600.0 - claude_loop.WAIT_MARGIN_S
    left["s"] = 300.0
    assert claude_loop._wait_bound({}, "server") == 300.0 - waits.SERVER_PASS_S, "never less than one pass can take"
    assert claude_loop._wait_bound({}, "bench") == 270.0, "a tenth of a short turn's, where a pass is shorter"
    left["s"] = 40.0
    assert claude_loop._wait_bound({}, "server") == 60.0
    left["s"] = None
    assert claude_loop._wait_bound({}, "server") is None, "no cap: the script's own default"
    assert "without waiting again" in claude_loop.SERVER_WAIT_WORDS
    assert "start the wait again" not in claude_loop.SERVER_WAIT_WORDS


def test_a_process_that_ended_and_was_not_reaped_is_gone(tmp_path):
    """A process that has ended stays in the table, a zombie, until its parent asks for it, and `kill -0` still
    answers for one. A wait that took it for running went to its bound, twice, over a server that had died in
    its first seconds."""
    port, pid = _free_port(), tmp_path / "server.pid"
    proc = _sleeper()
    pid.write_text(f"{proc.pid}\n")
    proc.terminate()  # ended, and this test does not wait for it yet: a zombie
    time.sleep(0.5)
    try:
        assert os.path.exists(f"/proc/{proc.pid}"), "still in the table"
        t0 = time.monotonic()
        said = _run(
            tmp_path,
            waits.SERVER,
            waits.server_script(
                port, process=waits.Process(pid_file=pid), pace=waits.Pace(bound_s=20, every_s=0.2, grace_s=0)
            ),
        )
        assert said == [waits.EXITED, waits.DONE] and time.monotonic() - t0 < 10
        out = tmp_path / "bench_output.json"
        assert _run(tmp_path, waits.BENCH, waits.bench_script(out, pid, every_s=0.2, bound_s=20)) == [
            waits.ENDED,
            waits.DONE,
        ]
    finally:
        proc.wait()
