# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract of the round's stop gates, its phase marks, ``server.pid`` and the reap of a child's whole tree."""

from __future__ import annotations

import json
import sys
import textwrap
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from hyperloom_common.proctree import running
from inference_suite.contracts import PRE_READY_BUSY_SILENCE_SEC, Deadlines, FailedStep, RunLayout
from inference_suite.frameworks import Framework
from inference_suite.runtime import watch
from inference_suite.runtime.phases import Phase, PhaseClock
from inference_suite.runtime.process import PidfileError, ServerPidfile, spawn
from inference_suite.runtime.watch import BootReaders, Exited, RoundGate, ServerWatch, Stop, wait_child

_DEADLINES = Deadlines(boot_sec=100, round_sec=1000, eval_sec=60, silence_sec=50, pre_ready_silence_sec=30)
_BUILD_LINE = "[aiter] [pid=7 pname=x] start build [module_cktile_gemm] under /tmp/jit\n"


def _gate(cancel=lambda: "", deadlines: Deadlines = _DEADLINES) -> RoundGate:
    return RoundGate(deadlines, cancel, started=0.0)


def test_round_gate_checks_cancel_then_absolute_deadline_then_budget():
    assert _gate().check(10.0) is None
    assert _gate(lambda: "operator").check(10.0) == Stop(FailedStep.CANCELLED, "operator")
    past = Deadlines(boot_sec=1, round_sec=1000, eval_sec=1, silence_sec=1, deadline_unix=int(time.time()) - 1)
    assert _gate(deadlines=past).check(10.0).step is FailedStep.DEADLINE_EXHAUSTED
    assert _gate().check(1000.0).step is FailedStep.ROUND_TIMEOUT


def _watch(tmp_path: Path, text: str = "") -> tuple[ServerWatch, Path]:
    log = tmp_path / "server.log"
    log.write_text(text, encoding="utf-8")
    return ServerWatch(log, 0, _DEADLINES, now=0.0), log


def test_an_aiter_build_is_activity_and_does_not_count_against_the_boot(tmp_path):
    server_watch, log = _watch(tmp_path, "loading\n" + _BUILD_LINE)
    server_watch.advance(1.0)
    # 200s quiet inside a cktile build: neither silent nor over the 100s boot budget.
    assert server_watch.before_ready(201.0, None) is None
    with log.open("a") as fh:
        fh.write("build done\n")
    server_watch.advance(201.0)
    assert server_watch.before_ready(230.0, None) is None
    with log.open("a") as fh:
        fh.write("capturing graphs\n")
    server_watch.advance(280.0)
    assert server_watch.before_ready(299.0, None) is None
    assert server_watch.before_ready(300.0, None).step is FailedStep.SERVER_BOOT_TIMEOUT


def test_pre_ready_silence_and_exit_end_the_boot(tmp_path):
    server_watch, _ = _watch(tmp_path, "loading\n")
    server_watch.advance(0.0)
    assert server_watch.before_ready(31.0, None).step is FailedStep.SERVER_SILENT_BEFORE_READY
    assert server_watch.before_ready(1.0, 1).step is FailedStep.SERVER_EXITED_BEFORE_READY


class _Cpu:
    """A CPU reader that answers the given totals in turn, the last one ever after."""

    def __init__(self, *totals: float | None) -> None:
        self._totals = list(totals)
        self.reads = 0

    def __call__(self) -> float | None:
        self.reads += 1
        return self._totals.pop(0) if len(self._totals) > 1 else self._totals[0]


class _Tree:
    """A per-process reader whose ``n``-th read answers ``reading(n)``."""

    def __init__(self, reading: Callable[[int], dict[int, int] | None]) -> None:
        self._reading = reading
        self.reads = 0

    def __call__(self) -> dict[int, int] | None:
        self.reads += 1
        return self._reading(self.reads - 1)


def _growing(per_sample: int) -> _Tree:
    """Two processes; the server's rank grows by ``per_sample`` bytes each read, its helper stays flat."""
    return _Tree(lambda n: {1: 150 << 30 if per_sample == 0 else (100 << 30) + per_sample * n, 2: 1 << 30})


def _flat() -> _Tree:
    return _growing(0)


def _boot(
    tmp_path: Path,
    cpu: _Cpu | None,
    until: float,
    deadlines: Deadlines = _DEADLINES,
    step: float = 1.0,
    rss: _Tree | None = None,
    io: _Tree | None = None,
) -> Stop | None:
    """Watch a boot whose log is silent from 0 to ``until``, advancing every ``step`` as a poll would, and the first
    stop."""
    log = tmp_path / "server.log"
    log.write_text("Finished streaming dequant\n", encoding="utf-8")
    server_watch = ServerWatch(log, 0, deadlines, now=0.0, readers=BootReaders(cpu, rss, io))
    now = 0.0
    server_watch.advance(now)
    while now < until:
        now += step
        server_watch.advance(now)
        stop = server_watch.before_ready(now, None)
        if stop is not None:
            return Stop(stop.step, f"{now:.0f} {stop.detail}")
    return None


def _per_sample(share: float) -> list[float]:
    """CPU totals growing by ``share`` of a CPU between reads, one read at spawn and one each sample."""
    return [share * watch.CPU_SAMPLE_SEC * index for index in range(20)]


def test_a_silent_boot_whose_processes_use_cpu_is_working(tmp_path):
    # 90 s of a silent log: three pre-ready silence limits, still inside the 100 s boot budget.
    assert _boot(tmp_path, _Cpu(*_per_sample(2.0)), until=90.0) is None
    assert _boot(tmp_path, _Cpu(*_per_sample(watch.CPU_ACTIVE_SHARE)), until=90.0) is None


def test_a_silent_boot_whose_processes_idle_is_stopped_at_the_limit(tmp_path):
    stop = _boot(tmp_path, _Cpu(*_per_sample(watch.CPU_ACTIVE_SHARE * 0.8)), until=90.0)
    assert stop == Stop(
        FailedStep.SERVER_SILENT_BEFORE_READY,
        "30 the server log was silent for 30.0s and its processes used under 0.25 of a CPU for 30.0s",
    )


def test_a_boot_whose_cpu_time_cannot_be_read_is_stopped_at_the_limit(tmp_path):
    stop = _boot(tmp_path, _Cpu(None), until=90.0)
    assert (
        stop is not None and stop.detail == "30 the server log was silent for 30.0s and its CPU time could not be read"
    )
    # Readable at spawn, then gone: the failed reads are no activity either.
    stop = _boot(tmp_path, _Cpu(0.0, None), until=90.0)
    assert stop is not None and stop.detail.startswith("30 ") and stop.detail.endswith("could not be read")


def test_cpu_time_that_falls_is_no_activity(tmp_path):
    # A busy process exits before its time is counted: the total drops, then stays flat.
    stop = _boot(tmp_path, _Cpu(100.0, 40.0, 40.0), until=90.0)
    assert stop is not None and stop.step is FailedStep.SERVER_SILENT_BEFORE_READY and stop.detail.startswith("30 ")


def test_silence_counts_from_the_last_stretch_that_used_cpu(tmp_path):
    # Busy until the read at 40 s, flat after it: silent from 40 s, stopped 30 s later.
    stop = _boot(tmp_path, _Cpu(0.0, 10.0, 20.0, 30.0, 40.0, 40.0), until=90.0)
    assert stop is not None and stop.detail.startswith("70 the server log was silent for 70.0s")
    assert stop.detail.endswith("for 30.0s")


#: The release config's budgets: a boot budget well past the busy-silence bound, the default pre-ready silence limit.
_LONG_BOOT = Deadlines(boot_sec=7200, round_sec=10000, eval_sec=60, silence_sec=50, pre_ready_silence_sec=1800)


def _busy(share: float, reads: int = 400) -> list[float]:
    return [share * watch.CPU_SAMPLE_SEC * index for index in range(reads)]


def test_a_busy_silent_boot_is_working_below_the_busy_silence_bound(tmp_path):
    bound = PRE_READY_BUSY_SILENCE_SEC
    assert (
        _boot(tmp_path, _Cpu(*_busy(2.0)), until=bound - watch.CPU_SAMPLE_SEC, deadlines=_LONG_BOOT, step=10.0) is None
    )


def test_a_busy_silent_boot_is_stopped_at_the_busy_silence_bound_as_a_possible_spin(tmp_path):
    stop = _boot(tmp_path, _Cpu(*_busy(2.0)), until=5000.0, deadlines=_LONG_BOOT, step=10.0)
    assert stop == Stop(
        FailedStep.SERVER_SILENT_BEFORE_READY,
        "3600 the server log was silent for 3600.0s while its processes stayed busy, which may be a spin",
    )


def test_a_flat_cpu_silent_boot_is_still_stopped_at_the_pre_ready_limit(tmp_path):
    stop = _boot(tmp_path, _Cpu(*_busy(0.0)), until=5000.0, deadlines=_LONG_BOOT, step=10.0)
    assert stop is not None and stop.step is FailedStep.SERVER_SILENT_BEFORE_READY
    assert stop.detail.startswith("1800 the server log was silent for 1800.0s and its processes used under")


def test_the_busy_silence_bound_never_cuts_below_the_pre_ready_limit(tmp_path):
    above = Deadlines(boot_sec=20000, round_sec=30000, eval_sec=60, silence_sec=50, pre_ready_silence_sec=5000)
    stop = _boot(tmp_path, _Cpu(*_busy(2.0, reads=700)), until=6000.0, deadlines=above, step=10.0)
    assert stop is not None and stop.detail.startswith("5000 the server log was silent for 5000.0s while its processes")


def test_a_boot_without_a_cpu_reader_says_so(tmp_path):
    stop = _boot(tmp_path, None, until=90.0)
    assert stop is not None and stop.detail == "30 the server log was silent for 30.0s and its CPU time was not watched"


def _boot_after(tmp_path: Path, line: str, until: float, later: str = "") -> Stop | None:
    """Watch a boot that logs ``line`` at 50 s and whose other ranks then keep using CPU, logging ``later`` at every
    later poll when it is given; the first stop."""
    log = tmp_path / "server.log"
    log.write_text("world_size=4 rank=0\n", encoding="utf-8")
    server_watch = ServerWatch(log, 0, _LONG_BOOT, now=0.0, readers=BootReaders(_Cpu(*_busy(3.0, reads=800))))
    for now in range(10, int(until) + 1, 10):
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"{line}\n" if now == 50 else later if now > 50 else "")
        server_watch.advance(now)
        stop = server_watch.before_ready(now, None) or server_watch.faulted(now)
        if stop is not None:
            return Stop(stop.step, f"{now} {stop.detail}")
    return None


_MEMORY_FAULT = "Warning: Queue error - HSA_STATUS_ERROR_MEMORY_FAULT"
_MEMORY_FAULT_ABORT = "Memory access fault by GPU node-2 (Agent handle: 0x3b0a) on address 0x1234000. Reason: Unknown."


@pytest.mark.parametrize("later", ["", "still waiting for rank 3\n", f"{_MEMORY_FAULT}\n"])
@pytest.mark.parametrize(
    "line",
    [
        _MEMORY_FAULT,
        _MEMORY_FAULT_ABORT,
        (
            ":0:rocdevice.cpp :3020: 22 us:  Callback: Queue 0x7f2b aborting with error : "
            "HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION: The agent attempted to access memory beyond the largest "
            "legal address."
        ),
        "\tHSA_STATUS_ERROR_EXCEPTION: An HSAIL operation resulted in a hardware exception.",
        "\tHSA_STATUS_ERROR_ILLEGAL_INSTRUCTION: The agent attempted to execute an illegal shader instruction.",
    ],
)
def test_a_boot_that_logged_a_gpu_fault_is_stopped_once_its_grace_is_over(tmp_path, line, later):
    stop = _boot_after(tmp_path, line, until=5000.0, later=later)
    assert stop is not None and stop.detail == f"350 not ready 300.0s after a GPU fault: {line.strip()}"
    assert stop.step is FailedStep.SERVER_GPU_FAULT


def test_a_failed_hsa_call_is_no_gpu_fault(tmp_path):
    line = "hsa_amd_memory_pool_allocate: HSA_STATUS_ERROR_OUT_OF_RESOURCES"
    assert _boot_after(tmp_path, line, until=1000.0) is None


def test_a_server_that_exits_after_a_gpu_fault_is_named_by_the_fault(tmp_path):
    server_watch, _ = _watch(tmp_path, f"{_MEMORY_FAULT}\nRuntimeError: Engine core initialization failed\n")
    server_watch.advance(0.0)
    assert server_watch.before_ready(20.0, None) is None
    assert server_watch.before_ready(20.0, 1) == Stop(
        FailedStep.SERVER_GPU_FAULT, f"exited with code 1 20.0s after a GPU fault: {_MEMORY_FAULT}"
    )


def test_a_gpu_fault_logged_between_a_poll_s_read_and_its_exit_check_names_the_exit(tmp_path):
    server_watch, log = _watch(tmp_path, "loading\n")
    server_watch.advance(0.0)
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"{_MEMORY_FAULT_ABORT}\n")
    assert server_watch.before_ready(0.0, -6) == Stop(
        FailedStep.SERVER_GPU_FAULT, f"exited with code -6 0.0s after a GPU fault: {_MEMORY_FAULT_ABORT}"
    )


def test_the_grace_of_a_gpu_fault_is_no_gate_checked_before_a_poll_looks_for_a_ready_server(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(f"{_MEMORY_FAULT}\n", encoding="utf-8")
    server_watch = ServerWatch(log, 0, _LONG_BOOT, now=0.0)
    server_watch.advance(0.0)
    over = watch.GPU_FAULT_GRACE_SEC
    assert server_watch.before_ready(over, None) is None
    assert server_watch.faulted(over - 1.0) is None
    assert server_watch.faulted(over).step is FailedStep.SERVER_GPU_FAULT


def test_log_growth_alone_restarts_the_silence_bound(tmp_path):
    server_watch, log = _watch(tmp_path, "loading\n")
    server_watch.advance(0.0)
    with log.open("a") as fh:
        fh.write("still loading\n")
    server_watch.advance(20.0)
    assert server_watch.before_ready(49.0, None) is None
    assert server_watch.before_ready(50.0, None).step is FailedStep.SERVER_SILENT_BEFORE_READY


def test_a_live_servers_cpu_is_not_activity(tmp_path):
    log = tmp_path / "server.log"
    log.write_text("Application startup complete\n", encoding="utf-8")
    cpu = _Cpu(*_per_sample(4.0))
    server_watch = ServerWatch(log, 0, _DEADLINES, now=0.0, readers=BootReaders(cpu))
    server_watch.advance(0.0)
    server_watch.mark_ready(1.0)
    for now in range(2, 60):
        server_watch.advance(float(now))
    assert cpu.reads == 1, "only the read at spawn: a live server's CPU is not read"
    assert server_watch.cpu_active_at is None
    assert server_watch.stalled(51.0).step is FailedStep.SERVER_STALLED


def test_live_server_gates(tmp_path):
    server_watch, log = _watch(tmp_path, "Application startup complete\n")
    server_watch.advance(0.0)
    assert server_watch.ready_logged
    server_watch.mark_ready(10.0)
    assert server_watch.stalled(59.0) is None
    server_watch.note_output(40.0)
    assert server_watch.stalled(89.0) is None
    assert server_watch.stalled(91.0).step is FailedStep.SERVER_STALLED
    with log.open("a") as fh:
        fh.write("RuntimeError: EngineCore encountered a fatal error\n")
    server_watch.advance(92.0)
    died = server_watch.died()
    assert died.step is FailedStep.SERVER_DIED and "EngineCore encountered a fatal error" in died.detail


_TREE = textwrap.dedent(
    """
    import subprocess, sys, time
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
    open(sys.argv[1], "w").write(str(child.pid))
    time.sleep(600)
    """
)


def _wait_gone(pid: int) -> bool:
    deadline = time.monotonic() + 10
    while running(pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def test_cancel_reaps_the_child_and_what_it_detached(tmp_path, monkeypatch):
    monkeypatch.setattr(watch, "POLL_SEC", 0.05)
    script, grandchild_file = tmp_path / "tree.py", tmp_path / "grandchild.pid"
    script.write_text(_TREE, encoding="utf-8")
    child = spawn((sys.executable, str(script), str(grandchild_file)), {}, tmp_path / "client" / "stdout.log")
    gate = RoundGate(_DEADLINES, lambda: "stop" if grandchild_file.exists() else "", time.monotonic())

    assert wait_child(child, gate) == Stop(FailedStep.CANCELLED, "stop")

    assert child.proc.returncode is not None
    assert _wait_gone(int(grandchild_file.read_text()))


def test_a_child_exit_is_its_returncode_and_its_leftovers_are_reaped(tmp_path):
    script, grandchild_file = tmp_path / "tree.py", tmp_path / "grandchild.pid"
    script.write_text(_TREE.replace("time.sleep(600)\n", "", 1).rstrip() + "\nraise SystemExit(4)\n", encoding="utf-8")
    child = spawn((sys.executable, str(script), str(grandchild_file)), {}, tmp_path / "out.log", tmp_path / "err.log")
    assert wait_child(child, RoundGate(_DEADLINES, lambda: "", time.monotonic())) == Exited(4)
    assert _wait_gone(int(grandchild_file.read_text()))


def test_live_check_stops_the_wait(tmp_path):
    child = spawn((sys.executable, "-c", "import time; time.sleep(600)"), {}, tmp_path / "out.log")
    died = Stop(FailedStep.SERVER_DIED, "gone")
    assert wait_child(child, RoundGate(_DEADLINES, lambda: "", time.monotonic()), lambda now: died) == died
    assert child.proc.returncode is not None


def test_phase_clock_keeps_each_first_mark_tells_listeners_and_writes_the_marks(tmp_path):
    heard: list[tuple[Phase, float]] = []
    clock = PhaseClock([lambda phase, mono: heard.append((phase, mono))])
    clock.mark(Phase.SPAWN, 1.0)
    clock.mark(Phase.READY, 2.0)
    clock.mark(Phase.READY, 3.0)
    layout = RunLayout(tmp_path)
    clock.write(layout)

    assert heard == [(Phase.SPAWN, 1.0), (Phase.READY, 2.0)]
    marks = json.loads(layout.phase_marks.read_text())["phase_marks"]
    assert [(mark["phase"], mark["mono"]) for mark in marks] == [("spawn", 1.0), ("ready", 2.0)]
    assert all(set(mark) == {"phase", "ts", "mono"} for mark in marks)


_RECORD = ServerPidfile(
    pid=10, pgid=10, start_time=5, run_mark="m", port=30000, framework=Framework.VLLM, launch_digest="sha256:x"
)


def test_pidfile_round_trips_and_refuses_what_it_did_not_write(tmp_path):
    path = tmp_path / "server.pid"
    _RECORD.write(path)
    assert ServerPidfile.read(path) == _RECORD
    assert set(json.loads(path.read_text())) == {
        "pid",
        "pgid",
        "start_time",
        "run_mark",
        "port",
        "framework",
        "launch_digest",
    }
    assert ServerPidfile.read(tmp_path / "absent.pid") is None
    path.write_text(json.dumps({**_RECORD.to_document(), "cmdline": "sglang"}))
    with pytest.raises(PidfileError, match="unknown key"):
        ServerPidfile.read(path)
    path.write_text("1234 1234\n")
    with pytest.raises(PidfileError, match="not JSON"):
        ServerPidfile.read(path)


def test_a_silent_boot_whose_memory_grows_is_working_past_both_silence_bounds(tmp_path):
    # CPU flat, the rank pre-faulting a mapped checkpoint: only the boot budget ends it.
    rss = _growing(watch.RSS_GROWTH_BYTES)
    assert _boot(tmp_path, _Cpu(0.0), until=7000.0, deadlines=_LONG_BOOT, step=10.0, rss=rss, io=_flat()) is None
    stop = _boot(tmp_path, _Cpu(0.0), until=8000.0, deadlines=_LONG_BOOT, step=10.0, rss=_growing(80 << 20), io=_flat())
    assert stop is not None and stop.step is FailedStep.SERVER_BOOT_TIMEOUT and stop.detail.startswith("7200 ")


def test_a_silent_boot_whose_reads_grow_is_working(tmp_path):
    io = _growing(watch.IO_GROWTH_BYTES)
    assert _boot(tmp_path, _Cpu(0.0), until=7000.0, deadlines=_LONG_BOOT, step=10.0, rss=_flat(), io=io) is None


def test_growth_under_the_threshold_is_no_progress(tmp_path):
    under = watch.RSS_GROWTH_BYTES - (1 << 20)
    stop = _boot(tmp_path, _Cpu(0.0), until=5000.0, deadlines=_LONG_BOOT, step=10.0, rss=_growing(under), io=_flat())
    assert stop is not None and stop.detail.startswith("1800 the server log was silent for 1800.0s, its resident")


def test_a_process_seen_in_one_read_only_is_no_progress(tmp_path):
    # A helper that starts (or a pid read once) brings its whole resident memory with it: not growth of the server.
    rss = _Tree(lambda n: {1: 100 << 30, 1000 + n: 1 << 30})
    stop = _boot(tmp_path, _Cpu(0.0), until=5000.0, deadlines=_LONG_BOOT, step=10.0, rss=rss, io=_flat())
    assert stop is not None and stop.detail.startswith("1800 ")


def test_a_boot_whose_memory_and_reads_are_flat_is_stopped_at_the_limit_naming_each(tmp_path):
    stop = _boot(tmp_path, _Cpu(0.0), until=5000.0, deadlines=_LONG_BOOT, step=10.0, rss=_flat(), io=_flat())
    assert stop == Stop(
        FailedStep.SERVER_SILENT_BEFORE_READY,
        "1800 the server log was silent for 1800.0s, its resident memory grew under 64 MiB per 10s for 1800.0s,"
        " its IO grew under 64 MiB per 10s for 1800.0s and its processes used under 0.25 of a CPU for 1800.0s",
    )


def test_cpu_alone_still_stops_at_the_busy_silence_bound(tmp_path):
    stop = _boot(tmp_path, _Cpu(*_busy(2.0)), until=5000.0, deadlines=_LONG_BOOT, step=10.0, rss=_flat(), io=_flat())
    assert stop == Stop(
        FailedStep.SERVER_SILENT_BEFORE_READY,
        "3600 the server log was silent for 3600.0s and its resident memory grew under 64 MiB per 10s for 3600.0s"
        " and its IO grew under 64 MiB per 10s for 3600.0s while its processes stayed busy, which may be a spin",
    )


def test_unreadable_memory_and_io_never_count(tmp_path):
    unread = _Tree(lambda n: None)
    stop = _boot(
        tmp_path, _Cpu(0.0), until=5000.0, deadlines=_LONG_BOOT, step=10.0, rss=unread, io=_Tree(lambda n: None)
    )
    assert stop == Stop(
        FailedStep.SERVER_SILENT_BEFORE_READY,
        "1800 the server log was silent for 1800.0s, its resident memory could not be read, its IO could not be read"
        " and its processes used under 0.25 of a CPU for 1800.0s",
    )
    # Readable only every other read: no two readings one sample apart, so even a huge jump is no progress.
    flicker = _Tree(lambda n: None if n % 2 else {1: n << 30})
    stop = _boot(tmp_path, _Cpu(0.0), until=5000.0, deadlines=_LONG_BOOT, step=10.0, rss=flicker, io=unread)
    assert stop is not None and stop.detail.startswith("1800 ")


def test_silence_counts_from_the_last_growth(tmp_path):
    # Memory grows until the read at 2000 s (read 200), flat after it: stopped 1800 s later.
    rss = _Tree(lambda n: {1: min(n, 200) * watch.RSS_GROWTH_BYTES})
    stop = _boot(tmp_path, _Cpu(0.0), until=6000.0, deadlines=_LONG_BOOT, step=10.0, rss=rss, io=_flat())
    assert stop is not None and stop.detail.startswith("3800 the server log was silent for 3800.0s, its resident")
    assert "grew under 64 MiB per 10s for 1800.0s" in stop.detail


def _load_line(rank: str, ended: bool) -> str:
    word = "end. elapsed=600.00 s" if ended else "begin. avail mem=235.00 GB"
    return f"[2026-11-28 10:00:00 {rank}] Load weight {word}\n"


def test_a_load_ends_only_once_every_rank_that_began_has_ended(tmp_path):
    """A rank logs its end before the barrier that waits for the others: one rank's end while another still loads is
    not the end of the load."""
    server_watch, log = _watch(tmp_path, _load_line("TP0", False) + _load_line("TP1", False))
    server_watch.advance(1.0)
    assert server_watch.weight_loads_ended == 0
    with log.open("a") as fh:
        fh.write(_load_line("TP1", True))
    server_watch.advance(2.0)
    assert server_watch.weight_loads_ended == 0, "TP0 still reads the checkpoint"
    with log.open("a") as fh:
        fh.write(_load_line("TP0", True))
    server_watch.advance(3.0)
    assert server_watch.weight_loads_ended == 1


def test_a_draft_load_counts_once_every_rank_has_ended_it(tmp_path):
    """The draft loads after every rank's target load; while a rank still reads it, only the target counts."""
    log = tmp_path / "server.log"
    log.write_text("".join(_load_line(rank, ended) for ended in (False, True) for rank in ("TP0", "TP1")))
    server_watch = ServerWatch(log, 0, _DEADLINES, now=0.0)
    server_watch.advance(1.0)
    assert server_watch.weight_loads_ended == 1
    with log.open("a") as fh:
        fh.write(_load_line("TP0", False) + _load_line("TP1", False) + _load_line("TP0", True))
    server_watch.advance(2.0)
    assert server_watch.weight_loads_ended == 0, "TP1 still reads the draft"
    with log.open("a") as fh:
        fh.write(_load_line("TP1", True))
    server_watch.advance(3.0)
    assert server_watch.weight_loads_ended == 2


def test_one_rank_s_two_loads_do_not_pass_for_the_other_s_draft(tmp_path):
    """Ranks logged one after the other: TP0's target and TP1's target are one load each, not a target and a draft."""
    log = tmp_path / "server.log"
    log.write_text("".join(_load_line(rank, ended) for rank in ("TP0", "TP1") for ended in (False, True)))
    server_watch = ServerWatch(log, 0, _DEADLINES, now=0.0)
    server_watch.advance(1.0)
    assert server_watch.weight_loads_ended == 1
