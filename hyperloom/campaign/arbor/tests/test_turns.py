# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What a turn starts inside the container (standalone), the turn ends."""

from __future__ import annotations

from arbor.execute import turns


# ── Inside the container ──────────────────────────────────────────────────────────────────────────────────────────

class _Box:
    """A stand-in for `docker exec <c> ps|kill`: a process table that SIGTERM empties."""

    def __init__(self, procs):
        self.procs = dict(procs)        # pid -> (ppid, stat, start, args)
        self.kills: list[list[str]] = []

    def __call__(self, container, argv, timeout=60):
        import subprocess as sp
        if argv[0] == "kill":
            self.kills.append(argv[2:])
            for pid in argv[2:]:
                self.procs.pop(int(pid), None)
            return sp.CompletedProcess(argv, 0, "", "")
        lines = [f"{pid} {ppid} {stat} {start} {args}" for pid, (ppid, stat, start, args) in self.procs.items()]
        lines.append(f"999 0 R Sat Nov  8 02:00:00 2026 {' '.join(turns._PS)}")       # the listing itself
        return sp.CompletedProcess(argv, 0, "\n".join(lines) + "\n", "")


def test_what_a_turn_started_in_the_container_is_stopped_roots_first(monkeypatch):
    t0 = "Sat Nov  8 01:00:00 2026"
    box = _Box({1: (0, "Ss", t0, "sleep infinity"), 7: (1, "Z", t0, "[python] <defunct>")})
    monkeypatch.setattr(turns, "_docker", box)
    monkeypatch.setattr(turns.time, "sleep", lambda s: None)
    before = turns.container_procs("c")
    assert (1, " ".join(t0.split())) in before and not [k for k in before if k[0] == 7]   # a zombie is gone already
    t1 = "Sat Nov  8 01:30:00 2026"
    box.procs.update({50: (1, "S", t1, "python -m ruppell run -- vllm serve --port 8899"),
                      51: (50, "Sl", t1, "vllm serve --port 8899"),
                      52: (1, "S", t1, "python bench_client.py")})
    stopped, running = turns.end_container_turn(before, "c", "agent", grace=0.2)
    assert stopped == [50, 52, 51] and running == []
    assert box.kills[0] == ["50", "52"]                                      # the roots, first
    assert 1 in box.procs                                                    # what ran before the turn stays


def test_a_kept_turn_or_an_unread_container_stops_nothing(monkeypatch):
    box = _Box({1: (0, "Ss", "Sat Nov  8 01:00:00 2026", "sleep infinity")})
    monkeypatch.setattr(turns, "_docker", box)
    before = turns.container_procs("c")
    box.procs[60] = (1, "S", "Sat Nov  8 01:40:00 2026", "vllm serve")
    assert turns.end_container_turn(before, "c", "server") == ([], [])       # the server turn's server stays
    assert turns.end_container_turn(None, "c", "agent") == ([], [])
    monkeypatch.setattr(turns, "_docker", lambda *a, **k: None)              # docker does not answer
    assert turns.container_procs("c") is None
    assert turns.end_container_turn(before, "c", "agent") == ([], [])
    assert not box.kills


def test_a_start_time_a_second_apart_in_two_listings_is_the_same_process(monkeypatch):
    """An older procps works `lstart` out anew at each listing, and one process can read a second apart: it is not
    new to the turn, and the bench that the stop signalled is not gone."""
    t0, t0_late, t1 = "Sat Nov  8 01:00:00 2026", "Sat Nov  8 01:00:01 2026", "Sat Nov  8 01:30:00 2026"
    script = "bash /packs/x/validator/bench.sh"
    monkeypatch.setattr(turns.time, "sleep", lambda s: None)
    box = _Box({1: (0, "Ss", t0, "sleep infinity"), 40: (1, "S", t0, "vllm serve --port 8899")})
    monkeypatch.setattr(turns, "_docker", box)
    before = turns.container_procs("c")
    box.procs.update({1: (0, "Ss", t0_late, "sleep infinity"), 40: (1, "S", t0_late, "vllm serve --port 8899"),
                      52: (1, "S", t1, "python bench_client.py")})
    assert turns.end_container_turn(before, "c", "agent", grace=0.2) == ([52], [])
    assert box.kills == [["52"]] and sorted(box.procs) == [1, 40]            # what ran before the turn stays
    box.procs[40] = (1, "S", "Sat Nov  8 01:00:03 2026", "python eval.py")   # the pid reused: a new process
    assert set(turns._new(before, turns.container_procs("c"))) == {40}
    assert turns._listed((40, "an unread start"), before) is False           # an unread start time: by the string

    class Drifts(_Box):                            # SIGTERM is ignored, and the start time reads a second later after
        def __call__(self, container, argv, timeout=60):
            import subprocess as sp
            if argv[0] == "kill":
                self.kills.append(argv[2:])
                self.procs = {pid: (ppid, stat, t0_late, args) for pid, (ppid, stat, _, args) in self.procs.items()}
                return sp.CompletedProcess(argv, 0, "", "")
            return super().__call__(container, argv, timeout)

    box = Drifts({70: (1, "S", t0, script)})
    monkeypatch.setattr(turns, "_docker", box)
    assert turns.stop_container_tree("c", script, grace=0.05) == ([70], [70]), "still running, and said so"


def _bench_box(t0: str) -> _Box:
    return _Box({1: (0, "Ss", t0, "sleep infinity")})


def _start_bench(box: _Box, t1: str) -> None:
    """What a bench turn started in the container: the pack's bench and its client, a server, and a stray tail."""
    box.procs.update({70: (1, "S", t1, "bash /packs/x/validator/bench.sh"),
                      71: (70, "Sl", t1, "python bench_client.py"),
                      80: (1, "Sl", t1, "vllm serve /m"),
                      90: (1, "S", t1, "tail -f /tmp/x")})


def test_the_bench_inside_the_container_is_left_by_its_turns_sweep_and_stopped_by_the_harness(monkeypatch):
    """Standalone, the detached bench is a `docker exec` whose script runs in the container: the bench turn's sweep
    leaves it to the harness, which waits for it, and the harness's stop reaches the script and its client there."""
    t0, t1 = "Sat Nov  8 01:00:00 2026", "Sat Nov  8 01:30:00 2026"
    monkeypatch.setattr(turns.time, "sleep", lambda s: None)
    monkeypatch.setattr(turns, "SERVER_PATTERN", "[v]llm serve")
    monkeypatch.setattr(turns, "BENCH_PATTERN", "bash /packs/x/validator/bench.sh")
    box = _bench_box(t0)
    monkeypatch.setattr(turns, "_docker", box)
    before = turns.container_procs("c")
    _start_bench(box, t1)
    assert turns.end_container_turn(before, "c", "bench", grace=0.2) == ([90], [])
    assert box.kills == [["90"]] and {70, 71, 80} <= set(box.procs), "the bench and the server run on"
    # The script dies at SIGTERM and leaves its client to init (the box keeps 71 listed, its parent gone): the tree
    # read before the first signal is what finds it.
    assert turns.stop_container_tree("c", turns.BENCH_PATTERN, grace=0.2) == ([70, 71], [])
    assert box.kills[-2:] == [["70"], ["71"]] and sorted(box.procs) == [1, 80]
    assert turns.stop_container_tree("c", turns.BENCH_PATTERN) == ([], []) and len(box.kills) == 3   # gone: no signal

    # Any other turn stops a bench it started, as before.
    box = _bench_box(t0)
    monkeypatch.setattr(turns, "_docker", box)
    before = turns.container_procs("c")
    _start_bench(box, t1)
    stopped, running = turns.end_container_turn(before, "c", "agent", grace=0.2)
    assert {70, 71} <= set(stopped) and running == [] and sorted(box.procs) == [1]

    # No container or no pattern: docker is not asked.
    box = _bench_box(t0)
    monkeypatch.setattr(turns, "_docker", box)
    calls = []
    monkeypatch.setattr(turns, "container_procs", lambda c: calls.append(c))
    assert turns.stop_container_tree(None, turns.BENCH_PATTERN) == ([], [])
    assert turns.stop_container_tree("c", None) == ([], [])
    assert not calls and not box.kills


def test_a_bench_that_ignores_sigterm_in_the_container_is_reported_and_a_reused_pid_is_not_it(monkeypatch):
    t0, t1 = "Sat Nov  8 01:00:00 2026", "Sat Nov  8 01:40:00 2026"
    script = "bash /packs/x/validator/bench.sh"

    class Deaf(_Box):                              # SIGTERM is recorded and ignored
        def __call__(self, container, argv, timeout=60):
            if argv[0] == "kill":
                self.kills.append(argv[2:])
                import subprocess as sp
                return sp.CompletedProcess(argv, 0, "", "")
            return super().__call__(container, argv, timeout)

    box = Deaf({70: (1, "S", t0, script)})
    monkeypatch.setattr(turns, "_docker", box)
    monkeypatch.setattr(turns.time, "sleep", lambda s: None)
    assert turns.stop_container_tree("c", script, grace=0.05) == ([70], [70])
    assert box.kills == [["70"], ["70"]]

    class Reused(_Box):                            # the script and its client die; their pids go to other processes
        def __call__(self, container, argv, timeout=60):
            done = super().__call__(container, argv, timeout)
            if argv[0] == "kill":
                self.procs.update({int(pid): (1, "S", t1, "python eval.py") for pid in argv[2:]})
            return done

    box = Reused({70: (1, "S", t0, script), 71: (70, "S", t0, "python bench_client.py")})
    monkeypatch.setattr(turns, "_docker", box)
    assert turns.stop_container_tree("c", script, grace=0.05) == ([70, 71], [])
    assert box.kills == [["70"], ["71"]], "each signalled once: a pid with another start time is not the bench"
    assert sorted(box.procs) == [70, 71], "the new owners of the pids run on"
