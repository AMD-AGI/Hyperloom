# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The stop inside the container, against a real Docker daemon: what test_turns shows on a fake process table.

Skipped unless ``ARBOR_TEST_DOCKER_IMAGE`` names an image that is already on this machine (the suite never pulls
one) and a daemon answers, on Linux. The image needs ``bash``, ``sleep``, and the ``ps`` and ``kill`` of procps:

    ARBOR_TEST_DOCKER_IMAGE=<image> python -m pytest arbor/tests/test_turns_docker.py -v -rs

One container, started and removed by this module under a name of its own: no GPU, no privilege, no mount. No other
container is listed or touched, and one this module could not remove ends by itself (``BOX_SECONDS``). A failure
prints the container's process listing.
"""

from __future__ import annotations

import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from arbor.execute import turns
from arbor.policy import claude_loop

IMAGE_ENV = "ARBOR_TEST_DOCKER_IMAGE"
IMAGE = os.environ.get(IMAGE_ENV, "").strip()
#: No test here may run longer: a `docker exec` that hangs fails the test, where it would hold the suite.
TEST_SECONDS = 50
#: The container's first process is a `sleep` of this long: a run that is killed before it removes its container
#: leaves one that ends, and is removed (``--rm``), by itself.
BOX_SECONDS = 900


def _run(argv: list[str], timeout: float = 20, **kw) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, **kw)
    except (OSError, subprocess.SubprocessError):
        return None


def _why(r: subprocess.CompletedProcess | None) -> str:
    if r is None:
        return "no answer in time"
    return f"exit {r.returncode}: {(r.stderr or r.stdout).strip()[-300:]}"


# The variable is read first: without it docker is not run at all.
if not IMAGE:
    pytest.skip(
        f"{IMAGE_ENV} is not set: it names a local image with bash and ps for the tests against a real Docker daemon",
        allow_module_level=True,
    )
if not sys.platform.startswith("linux"):
    pytest.skip(
        "the host side of the stop reads /proc and starts the bench with setsid: Linux only", allow_module_level=True
    )
if shutil.which("docker") is None:
    pytest.skip("docker is not on PATH", allow_module_level=True)
_info = _run(["docker", "info", "--format", "{{.ServerVersion}}"], timeout=8)
if _info is None or _info.returncode != 0:
    pytest.skip(f"no usable Docker daemon (`docker info`: {_why(_info)})", allow_module_level=True)
_image = _run(["docker", "image", "inspect", "--format", "{{.Id}}", IMAGE], timeout=8)
if _image is None or _image.returncode != 0:
    pytest.skip(
        f"the image {IMAGE!r} is not on this machine, and the suite does not pull one "
        f"(`docker image inspect`: {_why(_image)})",
        allow_module_level=True,
    )


@pytest.fixture(scope="module")
def box():
    """One idle container of this module's own, removed by the ID its start printed when the module ends."""
    name = f"arbor-test-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    # `--init=false`: the first process is the `sleep` whatever the daemon's default, and it reaps nothing.
    r = _run(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "--init=false",
            "--pull",
            "never",
            "--network",
            "none",
            "--name",
            name,
            "--entrypoint",
            "sleep",
            IMAGE,
            str(BOX_SECONDS),
        ],
        timeout=30,
    )
    if r is None:
        _remove_started(name)  # the client gave up; the daemon may still create it
        pytest.skip(f"the container did not start from {IMAGE!r} (`docker run`: {_why(r)})")
    if r.returncode != 0:  # nothing of ours was created: nothing is removed
        pytest.skip(f"the container did not start from {IMAGE!r} (`docker run`: {_why(r)})")
    ident = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else name
    try:
        up = _run(["docker", "inspect", "--format", "{{.State.Running}}", ident])
        if up is None or up.returncode != 0 or up.stdout.strip() != "true":
            pytest.skip(
                f"the container did not stay up: `sleep {BOX_SECONDS}` ended at once in {IMAGE!r} "
                f"(`docker inspect`: {_why(up)})"
            )
        for argv, what in (
            (turns._PS, "the listing turns._PS asks for (procps `ps`)"),
            (["bash", "-c", "exit 0"], "bash"),
            (["kill", "-0", "1"], "a `kill` program (procps or util-linux)"),
        ):
            r = _run(["docker", "exec", name, *argv])
            if r is None or r.returncode != 0:
                pytest.skip(f"the image {IMAGE!r} lacks {what}: `docker exec <c> {' '.join(argv)}`: {_why(r)}")
        yield name
    finally:
        _run(["docker", "rm", "-f", ident], timeout=30)  # the container this fixture started, by its ID


def _remove_started(name: str, seconds: float = 10) -> None:
    """Remove the container a `docker run` that did not answer may yet create under ``name``: the name is this
    module's own (its PID and eight random digits), and the removal is asked until no such container is left."""
    deadline = time.monotonic() + seconds
    while True:
        _run(["docker", "rm", "-f", name], timeout=10)
        gone = _run(["docker", "inspect", "--format", "{{.Id}}", name], timeout=10)
        if (gone is not None and gone.returncode != 0) or time.monotonic() >= deadline:
            return
        time.sleep(1)


@pytest.fixture(autouse=True)
def _bounded():
    """A test that hangs fails: pytest's own failure passes through the ``except`` clauses of the code under test."""

    def late(signum, frame):
        pytest.fail(f"the test ran over {TEST_SECONDS} s: a docker command hung, or a process did not end")

    old = signal.signal(signal.SIGALRM, late)
    signal.alarm(TEST_SECONDS)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


# ── helpers ─────────────────────────────────────────────────────────────────────────────────────────────────────


def _listing(box: str) -> dict:
    procs = turns.container_procs(box)
    assert procs is not None, f"`docker exec {box} {' '.join(turns._PS)}` gave no listing"
    return procs


def _show(box: str) -> str:
    """The container's processes, for a failure's message."""
    r = _run(["docker", "exec", box, *turns._PS])
    return f"\n--- processes in {box} ---\n{r.stdout if r else '(no listing)'}"


def _pids(box: str, command: str) -> list[int]:
    """The live processes in the container whose command is exactly ``command``."""
    return sorted(pid for (pid, _), (_, cmd) in _listing(box).items() if cmd.strip() == command)


def _until(check, seconds: float = 10, step: float = 0.2):
    """``check()``'s first true value within ``seconds``, else its last value."""
    deadline = time.monotonic() + seconds
    while True:
        got = check()
        if got or time.monotonic() >= deadline:
            return got
        time.sleep(step)


def _one(box: str, command: str) -> int:
    got = _until(lambda: _pids(box, command))
    assert len(got or []) == 1, f"expected one `{command}` in the container, found {got}{_show(box)}"
    return got[0]


def _write(box: str, path: str, text: str) -> None:
    r = _run(
        [
            "docker",
            "exec",
            "-i",
            box,
            "bash",
            "-c",
            f"mkdir -p {shlex.quote(os.path.dirname(path))} && cat > {shlex.quote(path)}",
        ],
        input=text,
    )
    assert r is not None and r.returncode == 0, f"could not write {path} in the container: {_why(r)}"


def _spawn(box: str, seconds: int) -> int:
    """A `sleep <seconds>` started in the container by a `docker exec` of its own; its pid there."""
    r = _run(["docker", "exec", "-d", box, "sleep", str(seconds)])
    assert r is not None and r.returncode == 0, f"`docker exec -d <c> sleep {seconds}`: {_why(r)}"
    return _one(box, f"sleep {seconds}")


class _Bench:
    """The pack's bench as standalone's step 1 starts it: ``iter_N/bench_run.sh`` (written by the loop, holding the
    `docker exec <c> bash <bench script>` line) under ``setsid nohup`` on this host, the bench script and its client
    (a ``sleep``) inside the container."""

    def __init__(self, box: str, iter_dir: Path, client_seconds: int, *, deaf: bool = False):
        self.box, self.iter_dir, self.client = box, iter_dir, f"sleep {client_seconds}"
        self.script = f"/tmp/{box}/bench_{client_seconds}.sh"
        self.pattern = claude_loop._bench_pattern(self.script)
        self.command = f"bash {self.script}"  # as `ps` lists it in the container
        assert self.pattern == self.command
        # `:` after the client keeps bash from replacing itself with it: the script and its client are two processes.
        _write(box, self.script, "#!/usr/bin/env bash\n" + ("trap '' TERM\n" if deaf else "") + f"{self.client}\n:\n")
        iter_dir.mkdir(parents=True, exist_ok=True)
        claude_loop._detach_bench(iter_dir, f"```bash\ndocker exec {box} bash {self.script}\n```\n")
        host_script, log = iter_dir / "bench_run.sh", iter_dir / "bench.log"
        # Step 1's line, as the bench agent's shell runs it.
        subprocess.run(
            [
                "bash",
                "-c",
                f"setsid nohup bash {shlex.quote(str(host_script))} > {shlex.quote(str(log))} 2>&1 < /dev/null &",
            ],
            check=True,
            timeout=10,
        )
        self.leader = _until(lambda: claude_loop._detached_bench_pid(iter_dir))
        assert self.leader, f"the detached bench did not start on this host: {self._log()}"
        try:
            self.pid = _one(box, self.command)  # inside the container
            self.client_pid = _one(box, self.client)
            parent = {pid: ppid for (pid, _), (ppid, _) in _listing(box).items()}
            assert parent.get(self.client_pid) == self.pid, f"the client is not the script's child{_show(box)}"
            # What makes the script the root of its tree, for the sweep and for the stop: `docker exec` starts it
            # from outside the container, so its parent there is none (0), or the first process at most.
            assert parent.get(self.pid) in (0, 1), (
                f"an exec'd process has a parent inside the container on this runtime: the script is not the root "
                f"of what the turn started{_show(box)}"
            )
        except BaseException:
            self.end_host_side()
            raise
        self.tree = sorted([self.pid, self.client_pid])

    def _log(self) -> str:
        try:
            return (self.iter_dir / "bench.log").read_text()[-500:]
        except OSError:
            return "(no bench.log)"

    def host_pids(self) -> list[int]:
        """The bench on this host that still runs: bench_run.sh and its `docker exec` client."""
        return [p for p in turns.bench_pids(self.leader) if turns._running(p)] if self.leader else []

    def running(self) -> list[int]:
        """Which of the script and its client still run in the container."""
        live = {pid for (pid, _) in _listing(self.box)}
        return sorted(live & set(self.tree))

    def end_host_side(self) -> None:
        """This test's own cleanup of the host side (the `docker exec` client holds nothing a SIGKILL would strand)."""
        turns._term(self.host_pids())
        if not _until(lambda: not self.host_pids(), 3):
            for pid in self.host_pids():
                _kill(pid)
            _until(lambda: not self.host_pids(), 3)


def _kill(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):  # it has exited, or its number is another's now
        pass


# ── the tests ───────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_real_listing_gives_each_process_by_pid_and_start_time(box):
    procs = _listing(box)
    assert procs, f"an empty listing{_show(box)}"
    for (pid, start), (ppid, cmd) in procs.items():
        assert isinstance(pid, int) and isinstance(ppid, int)
        assert len(start.split()) == 5, f"lstart is five fields (Sat Nov  8 01:00:00 2026), read {start!r}"
    assert [cmd for (pid, _), (_, cmd) in procs.items() if pid == 1] == [f"sleep {BOX_SECONDS}"], _show(box)
    assert {ppid for (pid, _), (ppid, _) in procs.items() if pid == 1} == {0}
    # The listing lists itself, and the sweep leaves it out; a process started since is new, by pid and start time.
    assert any(cmd.startswith(" ".join(turns._PS)) for _, cmd in procs.values()), _show(box)
    assert turns._new(procs, _listing(box)) == {}
    pid = _spawn(box, 311)
    new = turns._new(procs, _listing(box))
    assert set(new) == {pid} and new[pid][1] == "sleep 311", f"{new}{_show(box)}"
    # Over three boundaries of a second, a process is the same one in every listing. An older procps works `lstart`
    # out anew each time, a second apart at most (turns._listed): more than that, and what predates a turn would
    # look started by it.
    first, starts = _listing(box), {1: set(), pid: set()}
    for _ in range(12):
        time.sleep(0.25)
        later = _listing(box)
        for p, start in later:
            if p in starts:
                starts[p].add(start)
        assert turns._new(first, later) == {} and turns._new(later, first) == {}, (
            f"lstart is not stable in this image's ps: the start times read were {starts}{_show(box)}"
        )
    assert all(starts.values()), f"the first process or the `sleep 311` left the listing: {starts}{_show(box)}"


def test_the_bench_turns_sweep_spares_the_real_bench_and_any_other_turn_stops_it(box, tmp_path, monkeypatch):
    before = _listing(box)  # the turn starts
    bench = _Bench(box, tmp_path / "iter_1", 301)
    try:
        stray = _spawn(box, 302)  # something else the turn started in the container
        monkeypatch.setattr(turns, "SERVER_PATTERN", None)
        monkeypatch.setattr(turns, "BENCH_PATTERN", bench.pattern)
        stopped, running = turns.end_container_turn(before, box, "bench", grace=5)
        assert (stopped, running) == ([stray], []), f"only the stray is the bench turn's to stop{_show(box)}"
        assert _until(lambda: not _pids(box, "sleep 302")), f"the stray outlived SIGTERM{_show(box)}"
        assert bench.running() == bench.tree, f"the bench and its client run on{_show(box)}"
        assert bench.host_pids(), f"and so does its `docker exec` on this host: {bench._log()}"

        # Any other turn stops a bench it started: the script first, then the client it left to the first process.
        stopped, running = turns.end_container_turn(before, box, "agent", grace=3)
        assert sorted(stopped) == bench.tree and running == [], f"{stopped} {running}{_show(box)}"
        assert bench.running() == [], _show(box)
    finally:
        bench.end_host_side()


def test_the_script_outlives_its_docker_exec_client_and_the_harness_stop_reaches_it(box, tmp_path, monkeypatch, capsys):
    bench = _Bench(box, tmp_path / "iter_1", 303)
    try:
        other = _spawn(box, 304)  # not the bench's: a server, say
        clients = [p for p in bench.host_pids() if p != bench.leader]
        assert clients, f"no `docker exec` client under bench_run.sh on this host: {bench._log()}"
        for pid in clients:
            _kill(pid)  # the client alone, with no chance to say anything
        assert _until(lambda: not bench.host_pids()), "the host side of the bench did not end with its client"
        assert claude_loop._detached_bench_pid(bench.iter_dir) is None
        # The reason for the stop inside the container: with its client gone the script runs on there.
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            assert bench.running() == bench.tree, (
                f"the script ended with its `docker exec` client: on this daemon the host-side stop alone would do"
                f"{_show(box)}"
            )
            time.sleep(0.5)

        monkeypatch.setattr(turns, "CONTAINER", box)
        monkeypatch.setattr(turns, "BENCH_PATTERN", bench.pattern)
        claude_loop._stop_detached_bench(bench.iter_dir)  # no live bench.pid: the container is asked all the same
        said = capsys.readouterr().err
        assert bench.running() == [], f"the script or the client it orphaned is left{_show(box)}\n{said}"
        assert f"stopped the bench inside {box}: {bench.tree}" in said, said
        assert "still running" not in said, said
        assert _pids(box, "sleep 304") == [other], f"a process that is not the bench was stopped{_show(box)}"
        assert turns.stop_container_tree(box, bench.pattern, grace=2) == ([], []), "gone: nothing to signal"
    finally:
        bench.end_host_side()


def test_a_real_bench_that_ignores_sigterm_is_reported_as_still_running(box, tmp_path):
    bench = _Bench(box, tmp_path / "iter_1", 305, deaf=True)  # its client inherits the ignored SIGTERM
    try:
        stopped, running = turns.stop_container_tree(box, bench.pattern, grace=2)
        assert (stopped, running) == (bench.tree, bench.tree), f"{stopped} {running}{_show(box)}"
        assert bench.running() == bench.tree, "never SIGKILL: it is reported, and the module's container goes with it"
    finally:
        bench.end_host_side()
