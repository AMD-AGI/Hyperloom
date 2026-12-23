# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Every wait of the harness has a bound: a command it runs itself never holds the driver for ever, and an iteration
starts only if it fits the time that is left."""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

import pytest

import arbor
from arbor.execute import watch, workspace
from arbor.execute.workspace import HOST
from arbor.tests.test_iteration_exits import CLEAN, Turn, rows, run, stub, world

ROOT = Path(arbor.__file__).resolve().parent
#: The modules an iteration runs through. A command without a bound in one of them can hang a run.
HARNESS = [
    "driver.py",
    "component.py",
    "directions/revisit.py",
    "cli/repin.py",
    "records/retraction.py",
    "launcher/integrate.py",
    *sorted(f"master/{p.name}" for p in (ROOT / "master").glob("*.py")),
    # The loop is a package: its commands are held in every file of it, as the one module's were.
    *sorted(f"policy/claude_loop/{p.name}" for p in (ROOT / "policy" / "claude_loop").glob("*.py")),
    *sorted(f"execute/{p.name}" for p in (ROOT / "execute").glob("*.py")),
    *sorted(f"measure/{p.name}" for p in (ROOT / "measure").glob("*.py")),
    # component.py's code by subject lives in a folder beside it: its commands are held as the file's were.
    *sorted(f"component_parts/{p.name}" for p in (ROOT / "component_parts").glob("*.py")),
]


def test_the_harness_list_holds_the_parts_of_component_mode():
    """The list would go quiet, not red, for code that moved out of ``component.py``: the parts that run a command
    are in it."""
    assert {"component_parts/keeps.py", "component_parts/refusal.py"} <= set(HARNESS)


def test_the_harness_list_holds_every_file_of_the_loop():
    """The same for the loop, which is a package: its entry and each part are in the list, the part that runs the
    server's commands among them."""
    loop = {f"policy/claude_loop/{p.name}" for p in (ROOT / "policy" / "claude_loop").glob("*.py")}
    assert {"policy/claude_loop/__init__.py", "policy/claude_loop/server.py"} <= loop <= set(HARNESS)


def test_no_command_of_the_harness_runs_without_a_bound():
    """``subprocess.run`` and its kin name their ``timeout``; everything else goes through ``workspace.run_in``,
    which has one by default. A new call without either fails here."""
    unbounded = []
    for rel in HARNESS:
        for node in ast.walk(ast.parse((ROOT / rel).read_text())):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if getattr(node.func.value, "id", None) != "subprocess" or node.func.attr not in (
                "run",
                "check_output",
                "check_call",
                "call",
            ):
                continue
            keys = {k.arg for k in node.keywords}
            if "timeout" not in keys and None not in keys:  # **kwargs: the caller's, which run_in bounds
                unbounded.append(f"arbor/{rel}:{node.lineno}")
    assert unbounded == []


def test_a_harness_command_that_never_returns_is_given_up(monkeypatch):
    monkeypatch.setattr(workspace, "CALL_SECONDS", 0.3)
    with pytest.raises(workspace.CallTimeout, match=r"`sleep 5` did not finish in 0.3 s \(here\)"):
        workspace.run_in(HOST, ["sleep", "5"], capture_output=True)
    assert issubclass(workspace.CallTimeout, RuntimeError), "to a caller, a command that failed"
    # A caller's own bound stays the caller's to handle.
    with pytest.raises(subprocess.TimeoutExpired):
        workspace.run_in(HOST, ["sleep", "5"], capture_output=True, timeout=0.2)
    assert workspace.run_in(HOST, ["true"], capture_output=True).returncode == 0


def test_a_git_that_hangs_is_a_git_that_failed(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "CALL_SECONDS", 0.3)
    monkeypatch.setattr(workspace, "exec_argv", lambda container, argv, workdir, stdin=False: (["sleep", "5"], None))
    with pytest.raises(RuntimeError, match="did not finish"):
        workspace.git(HOST, str(tmp_path), "status")


def test_a_card_reading_that_hangs_is_no_reading(monkeypatch, capsys):
    def hangs(*a, **k):
        raise subprocess.TimeoutExpired(a[0], k.get("timeout"))

    monkeypatch.setattr(watch.subprocess, "run", hangs)
    assert watch.gpu_vram_used([0, 1]) == {}
    assert "rocm-smi did not answer" in capsys.readouterr().out
    assert watch.check_http("http://localhost:1/health") is False
    assert watch.tail_log("/tmp/server.log", container="c") == "(the log could not be read in time)"


def test_an_iteration_starts_only_if_it_fits_the_time_budget(tmp_path, monkeypatch, capsys):
    """Standalone, as under a host's deadline: once the session has measured an iteration, the next one starts only
    if its estimate ends inside the budget. A run used to start one with a minute left and overrun by its length."""
    cfg, session, ws = world(tmp_path)
    config = json.loads(cfg.read_text())
    config["time_budget_minutes"] = 10  # less than one estimated iteration (never under 15 minutes)
    cfg.write_text(json.dumps(config))
    stub(monkeypatch, ws, session, [CLEAN, Turn(edit="x = 3"), Turn(edit="x = 4")])

    assert run(cfg, 9) == 0

    assert len(rows(session, 1)) == 1, "nothing is measured yet: a guess does not end a run that has time"
    assert rows(session, 2) == [], "measured: the next one does not fit"
    assert "does not fit the time budget" in capsys.readouterr().out
    record = json.loads((session / "exit.json").read_text())
    assert record["reason"] == "done"
    assert "does not fit the time budget" in record["detail"], "a run with work left says why it ended"
    # A dealer tells a worker that ended for its time from one that finished by these words (``done`` is both).
    from arbor.launcher import intake

    assert intake.out_of_time({"ended": record["reason"], "detail": record["detail"]})
    config["time_budget_minutes"] = 0.0001  # spent before anything starts
    cfg.write_text(json.dumps(config))
    assert run(cfg, 9) == 0
    record = json.loads((session / "exit.json").read_text())
    assert record["reason"] == "done" and record["detail"].startswith("the time budget is spent"), record
    assert intake.out_of_time({"ended": record["reason"], "detail": record["detail"]})


def test_a_dossier_s_own_iteration_is_no_estimate_of_the_next_one(tmp_path, monkeypatch, capsys):
    """A session whose only iteration was a chapter's own (the dossier's, two hours) ended there, its map written and
    nothing started: the next iteration was estimated at the dossier's length. The estimate is from iterations of the
    next one's kind, and with none measured it is a guess, which ends no run that has time."""
    cfg, session, ws = world(tmp_path)
    config = json.loads(cfg.read_text())
    config["time_budget_minutes"] = 10
    cfg.write_text(json.dumps(config))
    stub(monkeypatch, ws, session, [CLEAN, Turn(edit="x = 3"), Turn(edit="x = 4")])
    assert run(cfg, 1) == 0
    doc = json.loads((session / "session.json").read_text())
    row = next(r for r in doc["lessons"] if r.get("iteration") == 1 and r.get("verdict"))
    row["chapter"], row["wall_s"] = "map", 144 * 60.0  # iteration 1 was the dossier's own
    (session / "session.json").write_text(json.dumps(doc))
    capsys.readouterr()

    assert run(cfg, 9) == 0

    said = capsys.readouterr().out
    assert len(rows(session, 2)) == 1, "an ordinary iteration has not been measured: the next one starts"
    assert rows(session, 3) == [] and "does not fit the time budget" in said, "measured now: the third does not fit"
    assert "q75 of 1 x1.15" in said, "by the one ordinary iteration, not by the dossier's"


def test_the_next_iteration_s_kind_is_told_from_the_map(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from arbor import chapters, component, directions, lifecycle, master

    s = SimpleNamespace(session_dir=tmp_path, campaign=object(), arbor_root=str(tmp_path))
    state = object()
    monkeypatch.setattr(lifecycle, "chapter_of", lambda campaign, st=None: "map")
    monkeypatch.setattr(chapters, "turn_runs", lambda campaign, chapter, arbor_root: ["dossier:discover"])
    monkeypatch.setattr(directions, "load", lambda root: ({"phase": "bootstrap", "pending": None}, None))
    assert master._next_kind(s, state) == component.CHAPTER_KIND, "a dossier round: the chapter's own iteration"
    monkeypatch.setattr(directions, "load", lambda root: ({"phase": "bootstrap", "pending": {"directions": []}}, None))
    assert master._next_kind(s, state) == component.ITERATION_KIND, "its map waits to start: the round's first"
    monkeypatch.setattr(directions, "load", lambda root: (None, None))
    monkeypatch.setattr(chapters, "turn_runs", lambda campaign, chapter, arbor_root: [])
    assert master._next_kind(s, state) == component.ITERATION_KIND, "a chapter with no run skill is the agent's turn"

    def broken(campaign, st=None):
        raise ValueError("no pack")

    monkeypatch.setattr(lifecycle, "chapter_of", broken)
    assert master._next_kind(s, state) is None, "not told: the estimate is from every iteration, as it was"


def test_every_wait_for_a_server_leaves_a_line_in_the_session(tmp_path, monkeypatch):
    """What a server's start cost had to be found with a new job: a worker's first start in a slot left no time
    anywhere, and an A/B's boot times were read finer than the ten seconds between two health polls."""
    from types import SimpleNamespace

    from arbor.policy import claude_loop

    session = tmp_path / "session"
    session.mkdir()
    (session / "session.json").write_text(json.dumps({"iteration": 3}))
    config = {"session_root": str(session), "port": 8123}
    answers = iter([1, 1, 0])
    monkeypatch.setattr(
        claude_loop.server, "_curl", lambda cfg, args, t, **k: SimpleNamespace(returncode=next(answers))
    )
    monkeypatch.setattr(claude_loop.server, "_server_alive", lambda cfg: True)
    monkeypatch.setattr(claude_loop.server, "WAIT_POLL_S", 0.01)
    monkeypatch.setattr(claude_loop.frameworks, "get", lambda cfg: SimpleNamespace(health_path="/health"))
    claude_loop._LAUNCHED.clear()

    claude_loop._starting("control")
    claude_loop._LAUNCHED[8123] = claude_loop.time.monotonic() - 40.0  # the harness started it forty seconds ago
    assert claude_loop._wait_healthy(config, timeout=5) is True
    # A server an agent's turn started: the harness's wait is known, its boot is not. One that never answers too.
    monkeypatch.setattr(claude_loop.server, "_curl", lambda cfg, args, t, **k: SimpleNamespace(returncode=1))
    assert claude_loop._wait_healthy(config, timeout=0.05) is False

    first, second = [json.loads(line) for line in (session / "server_starts.jsonl").read_text().splitlines()]
    assert (first["what"], first["iteration"], first["healthy"], first["port"]) == ("control", 3, True, 8123)
    assert first["poll_s"] == 0.01 and first["bound_s"] == 5 and 40.0 <= first["boot_s"] < 41.0
    assert 0 <= first["waited_s"] < 1.0, "the wait, not the boot"
    assert (second["what"], second["healthy"], second["boot_s"]) == (None, False, None), "said once, read once"
    assert second["bound_s"] == 0.05 and second["waited_s"] >= 0
    # A start and its label never outlive the start. One that gave no PID, or whose server is stopped, is
    # forgotten: its time must not be read as the boot of a server an agent starts an hour later.
    monkeypatch.setattr(claude_loop.server, "_launch_server", lambda cfg, extra_env=None: 0)
    claude_loop._starting("cold_bench")
    assert claude_loop._start_server(config) == 0 and 8123 not in claude_loop._LAUNCHED and not claude_loop._WHAT
    monkeypatch.setattr(claude_loop.server, "_launch_server", lambda cfg, extra_env=None: 4242)
    claude_loop._starting("control")
    assert claude_loop._start_server(config) == 4242 and 8123 in claude_loop._LAUNCHED
    monkeypatch.setattr("arbor.execute.preflight.stop_server", lambda *a, **k: {"status": "stopped"}, raising=False)
    monkeypatch.setattr("arbor.execute.preflight.stop_own_server", lambda *a, **k: {"status": "stopped"}, raising=False)
    try:
        claude_loop._stop_server(config, "", None)
    except Exception:  # noqa: BLE001 - the stop itself is not what this test is of
        pass
    assert 8123 not in claude_loop._LAUNCHED and not claude_loop._WHAT
    assert claude_loop._wait_healthy(config, timeout=0.02) is False
    third = json.loads((session / "server_starts.jsonl").read_text().splitlines()[-1])
    assert (third["what"], third["boot_s"]) == (None, None), "nothing of the stopped start is read"
    # A wait with no timeout given says the bound that applied, not null.
    monkeypatch.setattr(claude_loop.component, "server_boot_s", lambda cfg: 0.03)
    assert claude_loop._wait_healthy(config) is False
    assert json.loads((session / "server_starts.jsonl").read_text().splitlines()[-1])["bound_s"] == 0.03
    # No session, no line, and never an error: the log is not part of a measurement.
    assert claude_loop._wait_healthy({"port": 8123}, timeout=0.02) is False
    assert claude_loop._wait_healthy({"session_root": str(tmp_path / "nowhere"), "port": 8123}, timeout=0.02) is False


def test_no_start_of_a_server_is_handed_on_without_saying_what_it_is_for():
    """On a node every wait in the session's server starts had its name but one: the root's accuracy run was given
    the start as a bare function. A caller that hands the start or the wait on as a callback is found here."""
    import re
    from pathlib import Path

    import arbor

    bare = re.compile(r"(?:start|healthy)\s*=\s*(?:claude_loop\.)?_start_server\b(?!\()")
    found = []
    for path in sorted(Path(arbor.__file__).parent.rglob("*.py")):
        if "tests" in path.parts:
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if bare.search(line):
                found.append(f"{path.name}:{n}")
    assert found == [], f"a server start handed on with no name for its line: {found}"


# ── a command given up on in a container ─────────────────────────────────────────────────────────────────────────────

#: A `docker` that runs what `docker exec` is given on this machine, in a session of its own: ending the client
#: leaves the command running, as the real one does.
FAKE_DOCKER = """#!/bin/bash
shift
dir=
while [ $# -gt 0 ]; do case "$1" in -i) shift;; -w) dir=$2; shift 2;; -e) shift 2;; *) break;; esac; done
[ "$1" = gone ] && { echo "Error response from daemon: No such container: gone" >&2; exit 1; }
shift
[ -n "$dir" ] && cd "$dir"
setsid "$@" &
wait $!
"""


def _left(command: str, where=None) -> list[int]:
    """The processes whose whole command line is ``command`` and whose working directory is ``where`` (this
    process's own, without one). By directory, as the stop itself tells them: another suite on the same machine
    runs these tests with the same commands, and at the same moment its processes were counted here as left, and
    ended by this file's cleanup."""
    import os

    where = os.path.realpath(where or os.getcwd())
    out = subprocess.run(["pgrep", "-x", "-f", command], capture_output=True, text=True, timeout=10).stdout
    mine = []
    for pid in (int(p) for p in out.split()):
        try:
            if os.path.realpath(os.readlink(f"/proc/{pid}/cwd")) == where:
                mine.append(pid)
        except OSError:
            continue  # it ended meanwhile, or it is not ours to read
    return mine


def _end(pids: list[int]) -> None:
    """A test's cleanup: its own processes, by PID, never by a name another suite's processes carry too."""
    import os
    import signal

    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:  # it has exited
            pass


@pytest.fixture
def docker(tmp_path, monkeypatch):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "docker").write_text(FAKE_DOCKER)
    (bin_ / "docker").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_}:{__import__('os').environ['PATH']}")
    monkeypatch.setattr(workspace, "CALL_SECONDS", 1.0)
    return tmp_path


def test_a_command_given_up_on_in_a_container_is_stopped_there(docker):
    """The bound ends the `docker exec` client, not what it started. A `git add -A` given up on went on in the
    container and kept the index's lock, and putting the kept tree back failed on it."""
    work = docker / "work"
    work.mkdir()
    command = "sleep 31.4159"
    with pytest.raises(workspace.CallTimeout) as err:
        workspace.run_in("box", command.split(), workdir=str(work), capture_output=True)
    said = str(err.value)
    assert (
        "`sleep 31.4159` did not finish in 1.0 s (in box; what it had started in the container was stopped (SIGTERM to "
    ) in said
    assert _left(command, work) == [], "nothing of it is left to hold a lock"


def test_what_the_command_started_is_stopped_with_it(docker):
    """A harness command is often a shell around git. Stopping the shell alone left its children running, with
    the lock, under an error that said the process was stopped."""
    work, other = docker / "work", docker / "another-suite"
    work.mkdir()
    other.mkdir()
    # The same command in another directory, as another suite's run of this test has it at the same moment: it was
    # counted here as left, and this test failed about one suite in ten on a machine that ran two.
    decoy = subprocess.Popen(["sleep", "41.7071"], cwd=other)
    try:
        with pytest.raises(workspace.CallTimeout) as err:
            workspace.run_in("box", ["bash", "-c", "sleep 41.7071 | cat"], workdir=str(work), capture_output=True)
        assert "was stopped" in str(err.value)
        assert _left("sleep 41.7071", work) == [] and _left("bash -c sleep 41.7071 | cat", work) == []
        assert decoy.poll() is None and _left("sleep 41.7071", other) == [decoy.pid], "another's runs on"
    finally:
        decoy.kill()
        decoy.wait(timeout=10)


def test_a_process_that_was_gone_before_its_signal_is_no_container_that_cannot_be_read(tmp_path):
    """`sleep N | cat`: the signal that ends `sleep` closes `cat`'s input, and `cat` ends a moment before its own
    signal, which then fails. The script's status was that last `kill`'s: about one run in ten the error said that
    the container could not be read, and that nothing was stopped. Here the process has ended, and is not yet
    reaped, when its signal fails, as that last one's had."""
    work = tmp_path / "work"
    work.mkdir()
    proc = subprocess.Popen(["sleep", "47.3311"], cwd=work)
    try:
        # The stand-in for `kill`: the process ends by another's doing a moment before, and this signal fails.
        gone = 'kill() { command kill -KILL "$2" 2>/dev/null; sleep 0.3; return 1; }\n' + workspace._STOP_LEFT
        r = subprocess.run(
            ["sh", "-c", gone, "sh", "sleep 47.3311", str(work.resolve()), ""],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert (r.returncode, r.stdout.strip(), r.stderr.strip()) == (0, "", ""), "read, and nothing still runs"
    finally:
        proc.kill()
        proc.wait(timeout=10)


def test_a_process_that_could_not_be_signalled_and_still_runs_is_said_as_that(docker, monkeypatch):
    """The script ends 0 whatever a signal did. A found process whose signal fails while it runs on must not read
    as "no process of it was found": the script prints it as left, and the error says that it still runs."""
    work = docker / "work"
    work.mkdir()
    proc = subprocess.Popen(["sleep", "48.2727"], cwd=work)
    try:
        deaf = "kill() { return 1; }\n" + workspace._STOP_LEFT  # every signal fails; the process runs on
        r = subprocess.run(
            ["sh", "-c", deaf, "sh", "sleep 48.2727", str(work.resolve()), ""],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert (r.returncode, r.stdout.split()) == (0, [f"left:{proc.pid}"])
        monkeypatch.setattr(workspace, "_STOP_LEFT", deaf)
        said = workspace.stopped_inside("box", ["sleep", "48.2727"], str(work.resolve()))
        assert f"could not be sent SIGTERM and still runs ({proc.pid})" in said and "is not released" in said
        assert "no process of it was found" not in said and proc.poll() is None
        monkeypatch.undo()
        found = subprocess.run(
            ["sh", "-c", workspace._STOP_LEFT, "sh", "sleep 48.2727", str(work.resolve()), ""],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert (found.returncode, found.stdout.split()) == (0, [str(proc.pid)]), "the script itself stops it"
    finally:
        proc.kill()
        proc.wait(timeout=10)


def test_a_shell_that_became_its_one_command_is_found(docker):
    """`bash -c '<one command>'` replaces itself with the command: its command line is then the command's own."""
    work = docker / "work"
    work.mkdir()
    try:
        with pytest.raises(workspace.CallTimeout) as err:
            workspace.run_in("box", ["bash", "-c", "sleep 43.2109"], workdir=str(work), capture_output=True)
        assert "was stopped" in str(err.value) and _left("sleep 43.2109", work) == []
    finally:
        _end(_left("sleep 43.2109", work))


#: A parent that starts a child, says its PID, and never asks for it: the child ends and stays, unreaped.
LEAVES_A_ZOMBIE = (
    "import os, time\npid = os.fork()\nif pid == 0:\n    os._exit(0)\nprint(pid, flush=True)\ntime.sleep(60)\n"
)


def test_a_process_that_ended_and_was_not_reaped_is_gone():
    """Under a container's first process that reaps nothing, what a stopped command had started ends as a zombie:
    it still answers `kill -0`, and holds nothing. The wait took it for running, went to its bound, and the error
    said that what it holds is not released."""
    import os
    import sys
    import time

    def gone(*pids) -> bool:
        return subprocess.run(["sh", "-c", workspace._GONE, "sh", *map(str, pids)], timeout=10).returncode == 0

    parent = subprocess.Popen([sys.executable, "-c", LEAVES_A_ZOMBIE], stdout=subprocess.PIPE, text=True)
    try:
        zombie = int(parent.stdout.readline())
        state = ""
        for _ in range(50):
            state = Path(f"/proc/{zombie}/stat").read_text().rsplit(") ", 1)[1][:1]
            if state == "Z":
                break
            time.sleep(0.1)
        assert state == "Z", "the child has ended and its parent has not asked for it"
        os.kill(zombie, 0)  # it still answers: no error
        assert gone(zombie), "ended and unreaped: gone"
        assert not gone(parent.pid) and not gone(zombie, parent.pid), "one that runs is not"
    finally:
        parent.kill()
        parent.wait(timeout=10)
    assert gone(zombie, parent.pid), "and with both ended and reaped, none answers"


def test_a_command_with_no_directory_to_tell_it_by_is_not_stopped(docker):
    """With no working directory the same words could be another's, in the container or, where it shares the
    node's process table, on the node. Nothing is stopped, and the error says what may still run."""
    import os

    # A command of this test process's own: it runs where this process is, and another run of these tests from
    # the same directory would otherwise meet it there.
    command = f"sleep 45.{os.getpid()}"
    try:
        with pytest.raises(workspace.CallTimeout) as err:
            workspace.run_in("box", command.split(), capture_output=True)
        assert "no working directory to tell it by" in str(err.value) and "may still run" in str(err.value)
        assert len(_left(command)) == 1, "left as it was"  # started where this process is
    finally:
        _end(_left(command))


def test_a_container_that_cannot_be_read_is_said_as_that(docker):
    said = workspace.stopped_inside("gone", ["sleep", "1"], str(docker))
    assert "the container could not be read (docker exec exited 1: " in said and "No such container" in said
    assert "no process of it was found" not in said


def test_only_the_command_in_its_own_directory_is_stopped(docker):
    """Found by its whole command line and its working directory: the same command elsewhere is another's."""
    mine, other = docker / "mine", docker / "other"
    mine.mkdir()
    other.mkdir()
    command = "sleep 27.1828"
    bystander = subprocess.Popen(command.split(), cwd=other)
    try:
        with pytest.raises(workspace.CallTimeout):
            workspace.run_in("box", command.split(), workdir=str(mine), capture_output=True)
        assert _left(command, other) == [bystander.pid], "the one in another directory still runs"
        assert _left(command, mine) == [], "and the one that was given up on is stopped"
        assert "no process of it was found" in workspace.stopped_inside("box", ["sleep", "999.5"], str(mine))
    finally:
        bystander.terminate()
        bystander.wait()


def test_a_command_that_ignores_its_stop_is_said_and_left(docker, monkeypatch):
    """SIGTERM and no more. What still runs is said, with what that means, for whoever reads the error."""
    monkeypatch.setattr(workspace, "STOP_WAIT_S", 2)
    script = docker / "deaf.sh"
    script.write_text("#!/bin/bash\ntrap '' TERM\nsleep 23.1415 &\nwait\n")
    script.chmod(0o755)
    try:
        with pytest.raises(workspace.CallTimeout) as err:
            workspace.run_in("box", ["bash", str(script)], workdir=str(docker), capture_output=True)
        assert "was sent SIGTERM" in str(err.value) and "still runs" in str(err.value)
        assert "is not released" in str(err.value)
    finally:
        subprocess.run(["pkill", "-KILL", "-f", str(script)], timeout=10)  # the script's path is this test's own
        _end(_left("sleep 23.1415", docker))


def test_the_scan_of_the_process_table_runs_no_command_for_each_process(docker):
    """In a container that shares the node's process table the scan forked `sed` and `cut` for every process at
    every level, took longer than the stop's own call may, and nothing was stopped. It reads the table with the
    shell's own words: the commands it runs do not grow with the table."""
    script = workspace._STOP_LEFT
    loops = script.split("for p in /proc/[0-9]*; do")[1:]
    assert loops and all("$(" not in block.split("done")[0] for block in loops), "no command inside a table loop"
    assert "readlink" not in script and script.count("ls -l /proc/[0-9]*/cwd") == 1, "one `ls` for every cwd"
    # And it is quick where nothing matches: a directory no process is in.
    empty = docker / "nobody-here"
    empty.mkdir()
    import time

    t0 = time.monotonic()
    assert "no process of it was found" in workspace.stopped_inside("box", ["sleep", "998.7"], str(empty))
    assert time.monotonic() - t0 < 10
