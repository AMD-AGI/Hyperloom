# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract of the round's server lifecycle: own, boot and reuse, the reuse ownership checks, the ``server.log`` range
a boot or reuse round copies, cancel reaping the whole tree, and what ``stop`` reaps and leaves behind."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import time
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom_common.env import EnvValueError
from hyperloom_common.proctree import proc_identity, running
from hyperloom_common.weight_prefetch import WEIGHT_PREFETCH_ENV
from inference_suite.contracts import (
    Deadlines,
    FailedStep,
    Lifecycle,
    LifecycleMode,
    LogRange,
    ProfileConfig,
    RunLayout,
    RunPaths,
    SuiteConfig,
)
from inference_suite.contracts.layout import SERVER_PID, WEIGHT_PREFETCH
from inference_suite.frameworks import Framework
from inference_suite.runtime import process, server, watch
from inference_suite.runtime.phases import Phase, PhaseClock
from inference_suite.runtime.process import Reaped, ServerPidfile
from inference_suite.runtime.server import Server, ServerLaunch, ServerLifecycle, server_process_env, stop
from inference_suite.runtime.watch import Stop
from inference_suite.tests.test_config_contract import _config

pytestmark = pytest.mark.skipif(not Path("/proc/net/tcp").exists(), reason="needs Linux procfs")

_DIGEST = "sha256:" + "a" * 64
_READY_LINE = "Application startup complete"
_GPU_FAULT_LINE = "Warning: Queue error - HSA_STATUS_ERROR_MEMORY_FAULT"
_FAKE_SERVER = textwrap.dedent(
    """
    import http.server, os, subprocess, sys, time
    port, behaviour, worker_file = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    with open(worker_file, "w") as fh:
        fh.write(str(worker.pid))
    print("loading weights", flush=True)
    if behaviour == "exit":
        print("RuntimeError: Engine core initialization failed", flush=True)
        sys.exit(3)
    GPU_FAULT = "%s"
    if behaviour == "faulted":
        print(GPU_FAULT, flush=True)
    if behaviour == "aborted":
        print(GPU_FAULT, flush=True)
        os.abort()
    if behaviour in ("silent", "faulted"):
        time.sleep(600)

    UNPREPARED = {"data": [{"id": "m", "loom": {"registration": "failed", "error": {"message": "/models/GLM-5.3/program/llm.loom:127:21: PARSE/006: unknown op 'scalar.add_i'"}}}]}

    class Health(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if behaviour == "unprepared" and self.path == "/v1/status":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(__import__("json").dumps(UNPREPARED).encode())
                return
            healthy = self.path == "/health" and behaviour != "unprepared"
            self.send_response(200 if healthy else 503 if self.path == "/health" else 404)
            self.end_headers()

        def log_message(self, *args):
            pass

    httpd = http.server.HTTPServer(("127.0.0.1", port), Health)
    # "recovered" logs its fault and its ready line in one write, so a poll that reads the one reads the other.
    print((GPU_FAULT + "\\n" if behaviour == "recovered" else "") + "%s", flush=True)
    httpd.serve_forever()
    """
    % (_GPU_FAULT_LINE, _READY_LINE)
)


@pytest.fixture(autouse=True)
def _fast_polls(monkeypatch):
    monkeypatch.setattr(watch, "POLL_SEC", 0.05)
    monkeypatch.setattr(server, "POLL_SEC", 0.05)


@pytest.fixture(autouse=True)
def _free_gpus(monkeypatch):
    monkeypatch.setattr(server, "await_free_gpus", lambda gpus, gate: None)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class _Rig:
    """One fake framework server's launch, port and the files a test reads back."""

    def __init__(self, tmp_path: Path, behaviour: str = "serve", framework: Framework = Framework.SGLANG) -> None:
        self.tmp = tmp_path
        self.port = _free_port()
        script = tmp_path / "fake_server.py"
        script.write_text(_FAKE_SERVER, encoding="utf-8")
        self.worker_file = tmp_path / f"worker-{behaviour}.pid"
        self.launch = ServerLaunch(
            argv=(sys.executable, str(script), str(self.port), behaviour, str(self.worker_file)),
            env={"PATH": os.environ.get("PATH", "")},
            framework=framework,
            digest=_DIGEST,
        )

    def config(self, run: str, mode: LifecycleMode = LifecycleMode.OWN, **deadlines: float) -> SuiteConfig:
        base = _config()
        limits = {"boot_sec": 60, "round_sec": 120, "eval_sec": 60, "silence_sec": 60, **deadlines}
        return replace(
            base,
            server=replace(base.server, port=self.port, env_inherit=()),
            lifecycle=Lifecycle(mode, None if mode is LifecycleMode.OWN else str(self.pid_dir)),
            deadlines=Deadlines(**limits),
            paths=RunPaths(str(self.tmp / run), base.paths.tool_cache, base.paths.tool_manifest_sha256),
            profile=ProfileConfig(enabled=False),
        )

    @property
    def pid_dir(self) -> Path:
        return self.tmp / "pids"

    def worker_pid(self) -> int:
        return int(self.worker_file.read_text(encoding="utf-8"))

    def lifecycle(self, config: SuiteConfig, cancel=lambda: "", launch: ServerLaunch | None = None) -> ServerLifecycle:
        return ServerLifecycle(config, launch or self.launch, PhaseClock(), cancel)


def _gone(pid: int) -> bool:
    deadline = time.monotonic() + 10
    while running(pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def test_own_round_tears_its_server_down_and_deletes_its_pidfile(tmp_path):
    rig = _Rig(tmp_path)
    clock = PhaseClock()
    lifecycle = ServerLifecycle(rig.config("r1"), rig.launch, clock, lambda: "")
    acquired = lifecycle.acquire()
    assert isinstance(acquired, Server) and not acquired.reused
    layout = RunLayout(tmp_path / "r1")
    record = ServerPidfile.read(layout.root / SERVER_PID)
    assert record is not None and record.port == rig.port and record.launch_digest == _DIGEST
    assert record.pgid == record.pid and record.leader_alive
    assert json.loads((layout.root / SERVER_PID).read_text())["framework"] == "sglang"
    assert layout.read_ready_stamp() is not None
    assert acquired.check(time.monotonic()) is None

    released = lifecycle.release()

    assert released == server.Released(None, None, -signal.SIGTERM)
    assert not (layout.root / SERVER_PID).exists()
    assert _gone(record.pid) and _gone(rig.worker_pid())
    assert _READY_LINE in layout.server_log.read_text()
    assert [mark.phase for mark in clock.marks] == [Phase.SPAWN, Phase.READY, Phase.TEARDOWN]


@pytest.mark.parametrize(("real", "reaches"), [(False, True), (True, False)])
def test_a_simulation_the_host_exports_reaches_no_server_that_accepts_for_real(monkeypatch, real, reaches):
    monkeypatch.setenv("SGLANG_SIMULATE_ACC_LEN", "3.5")
    monkeypatch.setenv("SGLANG_OTHER", "1")
    config = replace(_config().server, env_inherit=("SGLANG_OTHER", "SGLANG_SIMULATE_ACC_LEN"), real_acceptance=real)

    env = server_process_env(config, Framework.SGLANG, {"SET": "1"})

    assert ("SGLANG_SIMULATE_ACC_LEN" in env) is reaches
    assert (env["SGLANG_OTHER"], env["SET"]) == ("1", "1")


@pytest.mark.parametrize("framework", [Framework.LOOM, Framework.SGLANG])
def test_inherited_hrx_masks_cannot_narrow_the_loom_cards_at_spawn(tmp_path, monkeypatch, framework):
    masks = ("HAL_VISIBLE_AMDGPU_DEVICES", "HAL_VISIBLE_RDNA_DEVICES", "HAL_VISIBLE_CDNA_DEVICES")
    for name in masks:
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("SOME_SERVER_SETTING", "keep")
    monkeypatch.setenv("HAL_AMD_GPU_ASSIGNMENT", "linux_device:226:129")

    rig = _Rig(tmp_path, framework=framework)
    config = rig.config("r1")
    config = replace(
        config, server=replace(config.server, env_inherit=(*masks, "SOME_SERVER_SETTING", "HAL_AMD_GPU_ASSIGNMENT"))
    )
    env = dict(rig.launch.env)
    if framework is Framework.LOOM:
        env["HAL_AMD_GPU_ASSIGNMENT"] = "linux_device:226:128"
    lifecycle = rig.lifecycle(config, launch=replace(rig.launch, env=env))

    try:
        assert isinstance(lifecycle.acquire(), Server)
        record = ServerPidfile.read(tmp_path / "r1" / SERVER_PID)
        assert record is not None
        spawned = dict(
            item.split("=", 1) for item in Path(f"/proc/{record.pid}/environ").read_text().split("\0") if item
        )
        assert spawned["SOME_SERVER_SETTING"] == "keep"
        if framework is Framework.LOOM:
            assert spawned["HAL_AMD_GPU_ASSIGNMENT"] == "linux_device:226:128"
            assert not (spawned.keys() & set(masks))
        else:
            assert spawned["HAL_AMD_GPU_ASSIGNMENT"] == "linux_device:226:129"
            assert {spawned[name] for name in masks} == {"1"}
    finally:
        lifecycle.release()


def test_the_server_starts_in_the_run_dir_not_the_callers_directory(tmp_path, monkeypatch):
    # ``python -m`` puts the current directory first on the import path; the caller's may hold a framework checkout.
    rig = _Rig(tmp_path)
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    lifecycle = rig.lifecycle(rig.config("r1"))
    assert isinstance(lifecycle.acquire(), Server)
    try:
        record = ServerPidfile.read(tmp_path / "r1" / SERVER_PID)
        assert record is not None
        assert os.readlink(f"/proc/{record.pid}/cwd") == str(tmp_path / "r1")
    finally:
        lifecycle.release()


def test_boot_then_reuse_rounds_each_copy_their_range_of_the_live_log(tmp_path):
    rig = _Rig(tmp_path)
    boot = rig.lifecycle(rig.config("boot", LifecycleMode.BOOT))
    assert isinstance(boot.acquire(), Server)
    booted = boot.release()
    live_log = rig.pid_dir / "server.log"
    boot_end = live_log.stat().st_size
    assert booted == server.Released(LogRange(0, boot_end), None)
    assert (tmp_path / "boot" / "server.log").read_bytes() == live_log.read_bytes()
    record = ServerPidfile.read(rig.pid_dir / "server.pid")
    assert record is not None and record.leader_alive

    reuse = rig.lifecycle(rig.config("reuse", LifecycleMode.REUSE))
    acquired = reuse.acquire()
    assert isinstance(acquired, Server) and acquired.reused
    with live_log.open("a") as log:
        log.write("Decode batch. gen throughput (token/s): 100.0\n")
    reused = reuse.release()

    assert reused == server.Released(LogRange(boot_end, live_log.stat().st_size), None)
    assert (tmp_path / "reuse" / "server.log").read_text() == "Decode batch. gen throughput (token/s): 100.0\n"
    assert RunLayout(tmp_path / "reuse").read_ready_stamp().boot_sec == 0
    assert record.leader_alive

    outcome = stop(rig.pid_dir)
    assert record.pid in outcome.reaped and rig.worker_pid() in outcome.reaped and not outcome.survivors
    assert not (rig.pid_dir / "server.pid").exists()


@pytest.fixture
def booted(tmp_path):
    rig = _Rig(tmp_path)
    boot = rig.lifecycle(rig.config("boot", LifecycleMode.BOOT))
    assert isinstance(boot.acquire(), Server)
    boot.release()
    yield rig
    stop(rig.pid_dir)


def _rewrite_pidfile(rig: _Rig, **changes) -> None:
    path = rig.pid_dir / "server.pid"
    record = ServerPidfile.read(path)
    replace(record, **changes).write(path)


def _reuse_refusal(rig: _Rig, run: str, launch: ServerLaunch | None = None) -> Stop:
    lifecycle = rig.lifecycle(rig.config(run, LifecycleMode.REUSE), launch=launch)
    refused = lifecycle.acquire()
    assert isinstance(refused, Stop) and refused.step is FailedStep.REUSE_NOT_OWNED
    released = lifecycle.release()
    assert released.log_range is not None and released.log_range.start == released.log_range.end
    assert (rig.tmp / run / "server.log").read_bytes() == b""
    return refused


def test_a_loom_reuse_requires_a_server_started_with_the_mask_exclusions(tmp_path):
    rig = _Rig(tmp_path, framework=Framework.LOOM)
    boot = rig.lifecycle(rig.config("boot", LifecycleMode.BOOT))
    try:
        assert isinstance(boot.acquire(), Server)
        boot.release()
        reuse = rig.lifecycle(rig.config("reuse", LifecycleMode.REUSE))
        acquired = reuse.acquire()
        assert isinstance(acquired, Server) and acquired.reused
        reuse.release()
        _rewrite_pidfile(rig, launch_digest=_DIGEST)
        assert "this round's is" in _reuse_refusal(rig, "pre-filter-server").detail
    finally:
        stop(rig.pid_dir)


def test_reuse_needs_the_pidfile(booted):
    (booted.pid_dir / "server.pid").rename(booted.pid_dir / "elsewhere.pid")
    assert "records no server" in _reuse_refusal(booted, "r").detail
    (booted.pid_dir / "elsewhere.pid").rename(booted.pid_dir / "server.pid")


def test_reuse_needs_the_recorded_incarnation(booted):
    record = ServerPidfile.read(booted.pid_dir / "server.pid")
    _rewrite_pidfile(booted, start_time=record.start_time + 1)
    assert "no longer the process" in _reuse_refusal(booted, "r").detail
    _rewrite_pidfile(booted, start_time=record.start_time)


def test_reuse_needs_the_listener_in_the_recorded_group(booted, tmp_path):
    record = ServerPidfile.read(booted.pid_dir / "server.pid")
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
    try:
        start_time = proc_identity(other.pid)[1]
        _rewrite_pidfile(booted, pid=other.pid, pgid=other.pid, start_time=start_time)
        assert "does not hold the listener" in _reuse_refusal(booted, "r").detail
    finally:
        other.kill()
        other.wait()
        replace(record).write(booted.pid_dir / "server.pid")


def test_reuse_needs_the_same_launch(booted):
    other = replace(booted.launch, digest="sha256:" + "b" * 64)
    assert "this round's is" in _reuse_refusal(booted, "r", launch=other).detail
    assert isinstance(booted.lifecycle(booted.config("ok", LifecycleMode.REUSE)).acquire(), Server)


def test_cancel_during_boot_reaps_the_whole_tree(tmp_path):
    rig = _Rig(tmp_path, "silent")
    lifecycle = rig.lifecycle(rig.config("r1"), cancel=lambda: "operator stop" if rig.worker_file.exists() else "")

    stopped = lifecycle.acquire()

    assert stopped == Stop(FailedStep.CANCELLED, "operator stop")
    assert _gone(rig.worker_pid())
    assert not (tmp_path / "r1" / "server.pid").exists()
    assert lifecycle.release() == server.Released(None, None, -signal.SIGTERM)


@pytest.mark.parametrize("busy", [True, False, "rss"])
def test_a_silent_boot_is_working_while_its_processes_use_cpu(tmp_path, monkeypatch, busy):
    rig = _Rig(tmp_path, "silent")
    reads: list[int] = []
    rss_reads: list[int] = []

    def cpu_sec(pid: int) -> float:
        reads.append(pid)
        return 100.0 * len(reads) if busy is True else 1.0

    def rss_bytes(pid: int) -> dict[tuple[int, int], int]:
        rss_reads.append(pid)
        # CPU flat, resident memory growing: a rank pre-faulting a checkpoint mapped from a network filesystem.
        return {(pid, 1): (watch.RSS_GROWTH_BYTES * 1000 * len(rss_reads)) if busy == "rss" else 1 << 30}

    monkeypatch.setattr(server, "tree_cpu_sec", cpu_sec)
    monkeypatch.setattr(server, "tree_rss_bytes", rss_bytes)
    monkeypatch.setattr(watch, "CPU_SAMPLE_SEC", 0.05)
    stamped: list[float] = []
    write = RunLayout.write_boot_active_stamp

    def record(layout: RunLayout, active_unix: float) -> None:
        stamped.append(active_unix)
        write(layout, active_unix)

    monkeypatch.setattr(RunLayout, "write_boot_active_stamp", record)
    started = time.monotonic()
    config = rig.config("r1", pre_ready_silence_sec=0.5)
    lifecycle = rig.lifecycle(config, cancel=lambda: "enough" if time.monotonic() - started > 2.0 else "")

    before = time.time()
    stopped = lifecycle.acquire()
    after = time.time()

    layout = RunLayout(tmp_path / "r1")
    assert reads and len(set(reads)) == 1, "the CPU time read is the spawned server's"
    assert set(rss_reads) == set(reads), "the resident memory read is the spawned server's"
    if busy:
        assert stopped == Stop(FailedStep.CANCELLED, "enough")
        # A watcher outside the round sees the boot only while the stamp keeps moving, in wall-clock seconds.
        assert len(stamped) >= 2 and all(a < b for a, b in zip(stamped, stamped[1:])), stamped
        assert before <= stamped[0] and stamped[-1] <= after, (before, stamped, after)
        assert float(layout.boot_active_stamp.read_text()) == pytest.approx(stamped[-1], abs=1e-3)
    else:
        assert isinstance(stopped, Stop) and stopped.step is FailedStep.SERVER_SILENT_BEFORE_READY
        assert "its processes used under 0.25 of a CPU for" in stopped.detail
        assert not layout.boot_active_stamp.exists() and not stamped
    lifecycle.release()


def test_a_server_that_exits_before_ready_names_why(tmp_path):
    rig = _Rig(tmp_path, "exit")
    stopped = rig.lifecycle(rig.config("r1")).acquire()
    assert isinstance(stopped, Stop) and stopped.step is FailedStep.SERVER_EXITED_BEFORE_READY
    assert "Engine core initialization failed" in stopped.detail
    assert _gone(rig.worker_pid())


def test_a_boot_not_ready_when_the_grace_of_its_gpu_fault_ends_is_stopped_for_the_fault(tmp_path, monkeypatch):
    monkeypatch.setattr(watch, "GPU_FAULT_GRACE_SEC", 0.0)
    rig = _Rig(tmp_path, "faulted")
    stopped = rig.lifecycle(rig.config("r1")).acquire()
    assert stopped == Stop(FailedStep.SERVER_GPU_FAULT, f"not ready 0.0s after a GPU fault: {_GPU_FAULT_LINE}")
    assert _gone(rig.worker_pid())


def test_a_server_that_aborts_on_a_gpu_fault_ends_its_boot_at_once_for_the_fault(tmp_path):
    rig = _Rig(tmp_path, "aborted")
    stopped = rig.lifecycle(rig.config("r1")).acquire()
    assert isinstance(stopped, Stop) and stopped.step is FailedStep.SERVER_GPU_FAULT
    assert stopped.detail.startswith("exited with code -6 ") and stopped.detail.endswith(_GPU_FAULT_LINE)
    assert _gone(rig.worker_pid())


def test_a_server_found_ready_at_the_poll_the_grace_of_its_gpu_fault_ends_on_is_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(watch, "GPU_FAULT_GRACE_SEC", 0.0)
    rig = _Rig(tmp_path, "recovered")
    lifecycle = rig.lifecycle(rig.config("r1"))
    try:
        assert isinstance(lifecycle.acquire(), Server)
    finally:
        lifecycle.release()
    assert _GPU_FAULT_LINE in (tmp_path / "r1" / "server.log").read_text(encoding="utf-8")


def test_a_gpu_fault_an_earlier_client_left_in_the_pid_dir_does_not_stop_a_boot(tmp_path, monkeypatch):
    monkeypatch.setattr(watch, "GPU_FAULT_GRACE_SEC", 0.0)
    rig = _Rig(tmp_path)
    stale = rig.pid_dir / "aiperf_artifacts" / "logs" / "aiperf.log"
    stale.parent.mkdir(parents=True)
    stale.write_text(f"{_GPU_FAULT_LINE}\n", encoding="utf-8")
    boot = rig.lifecycle(rig.config("boot", LifecycleMode.BOOT))
    try:
        assert isinstance(boot.acquire(), Server)
        boot.release()
    finally:
        stop(rig.pid_dir)


def test_a_server_that_stays_up_without_its_model_names_the_server_s_error_before_its_boot_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_PREPARE_STATUS_SEC", 0.1)
    rig = _Rig(tmp_path, "unprepared", Framework.LOOM)
    started = time.monotonic()
    stopped = rig.lifecycle(rig.config("r1")).acquire()

    assert isinstance(stopped, Stop) and stopped.step is FailedStep.SERVER_MODEL_FAILED
    assert stopped.detail == "m: program/llm.loom:127:21: PARSE/006: unknown op 'scalar.add_i'", (
        "the model's path is dropped"
    )
    assert time.monotonic() - started < 30
    assert _gone(rig.worker_pid())


def test_a_server_whose_framework_reports_no_preparation_waits_for_its_health(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_PREPARE_STATUS_SEC", 0.1)
    rig = _Rig(tmp_path, "unprepared")
    stopped = rig.lifecycle(rig.config("r1", boot_sec=2)).acquire()

    assert isinstance(stopped, Stop) and stopped.step is FailedStep.SERVER_BOOT_TIMEOUT


def test_a_taken_port_is_refused_before_spawning(tmp_path):
    rig = _Rig(tmp_path)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", rig.port))
        sock.listen()
        stopped = rig.lifecycle(rig.config("r1")).acquire()
    assert isinstance(stopped, Stop) and stopped.step is FailedStep.PORT_IN_USE
    assert not rig.worker_file.exists()


def _pinned(config: SuiteConfig, *cpus: int) -> SuiteConfig:
    return replace(config, server=replace(config.server, cpus=cpus))


def test_a_server_runs_on_the_cpus_its_config_names(tmp_path):
    rig = _Rig(tmp_path)
    cpu = min(os.sched_getaffinity(0))
    lifecycle = rig.lifecycle(_pinned(rig.config("r1"), cpu))
    assert isinstance(lifecycle.acquire(), Server)
    try:
        assert os.sched_getaffinity(rig.worker_pid()) == {cpu}
    finally:
        lifecycle.release()


def test_a_server_and_the_workers_it_starts_cannot_write_core_dumps_and_end_at_a_gpu_fault(tmp_path):
    # A rank that faults the GPU makes ROCr dump its GPU memory into the cwd: 154 GiB per rank of one large model.
    # With dumps off, HIP keeps a rank that faulted running unless this switch is 0.
    rig = _Rig(tmp_path)
    asked = {"HSA_DISABLE_COREDUMP_ON_EXCEPTION": "0", "HIP_SKIP_ABORT_ON_GPU_ERROR": "1"}
    lifecycle = rig.lifecycle(rig.config("r1"), launch=replace(rig.launch, env={**rig.launch.env, **asked}))
    assert isinstance(lifecycle.acquire(), Server)
    try:
        limits = Path(f"/proc/{rig.worker_pid()}/limits").read_text(encoding="utf-8")
        environ = Path(f"/proc/{rig.worker_pid()}/environ").read_bytes().split(b"\0")
    finally:
        lifecycle.release()
    core = next(line for line in limits.splitlines() if line.startswith("Max core file size"))
    assert core.split()[4:6] == ["0", "0"], core
    assert b"HSA_DISABLE_COREDUMP_ON_EXCEPTION=1" in environ and b"HIP_SKIP_ABORT_ON_GPU_ERROR=0" in environ


def test_an_unpinned_child_runs_no_python_between_fork_and_exec(tmp_path, monkeypatch):
    # Rounds spawn from threaded processes, where a preexec_fn can deadlock the child before it execs.
    kwargs = {}
    popen = subprocess.Popen

    def recording_popen(*args, **kw):
        kwargs.update(kw)
        return popen(*args, **kw)

    monkeypatch.setattr(subprocess, "Popen", recording_popen)
    process.spawn([sys.executable, "-c", "pass"], dict(os.environ), tmp_path / "out.log").proc.wait()
    assert kwargs["preexec_fn"] is None


def test_cpus_the_server_cannot_run_on_are_refused_before_spawning(tmp_path):
    rig = _Rig(tmp_path)
    stopped = rig.lifecycle(_pinned(rig.config("r1"), min(os.sched_getaffinity(0)), 100_000)).acquire()
    assert isinstance(stopped, Stop) and stopped.step is FailedStep.CONFIG_INVALID
    assert "CPU 100000" in stopped.detail and not rig.worker_file.exists()


@pytest.mark.parametrize("mode", [LifecycleMode.OWN, LifecycleMode.BOOT])
def test_gpus_that_are_not_free_are_refused_before_spawning(tmp_path, monkeypatch, mode):
    rig = _Rig(tmp_path)
    asked: list[tuple[int, ...]] = []
    held = Stop(FailedStep.GPUS_UNAVAILABLE, "GPU 0 (amd-smi card 0): held by pid 9 (vllm)")
    monkeypatch.setattr(server, "await_free_gpus", lambda gpus, gate: asked.append(gpus) or held)
    config = rig.config("r1", mode)

    stopped = rig.lifecycle(config).acquire()

    assert stopped == held
    assert asked == [config.server.gpus]
    assert not rig.worker_file.exists() and not (rig.pid_dir / "server.pid").exists()


def test_reuse_and_external_rounds_start_no_server_so_check_no_gpus(booted, monkeypatch):
    monkeypatch.setattr(server, "await_free_gpus", lambda gpus, gate: pytest.fail("checked the GPUs of a found server"))
    external = replace(booted.config("r-external"), lifecycle=Lifecycle(LifecycleMode.EXTERNAL))
    for config in (booted.config("r-reuse", LifecycleMode.REUSE), external):
        lifecycle = booted.lifecycle(config)
        assert isinstance(lifecycle.acquire(), Server)
        lifecycle.release()


def test_stop_reaps_the_workers_by_run_mark_once_the_leader_is_gone(booted):
    record = ServerPidfile.read(booted.pid_dir / "server.pid")
    worker = booted.worker_pid()
    os.kill(record.pid, signal.SIGKILL)
    assert _gone(record.pid) and running(worker)

    outcome = stop(booted.pid_dir)

    assert worker in outcome.reaped and record.pid not in outcome.reaped
    assert _gone(worker) and not (booted.pid_dir / "server.pid").exists()


def test_stop_keeps_the_pidfile_while_a_member_outlives_sigkill(booted, monkeypatch):
    real_reap = server.reap
    monkeypatch.setattr(server, "reap", lambda roots, mark: Reaped(real_reap(roots, mark).reaped, (4242,)))
    assert stop(booted.pid_dir).survivors == (4242,)
    assert (booted.pid_dir / "server.pid").exists()


def test_own_teardown_with_a_survivor_keeps_the_pidfile_and_says_so(tmp_path, monkeypatch):
    rig = _Rig(tmp_path)
    lifecycle = rig.lifecycle(rig.config("r1"))
    assert isinstance(lifecycle.acquire(), Server)
    real_reap = process.reap
    monkeypatch.setattr(process, "reap", lambda roots, mark: Reaped(real_reap(roots, mark).reaped, (4242,)))

    released = lifecycle.release()

    assert released.teardown is not None and released.teardown.step is FailedStep.TEARDOWN_INCOMPLETE
    assert (tmp_path / "r1" / "server.pid").exists()
    monkeypatch.undo()
    assert not stop(tmp_path / "r1").survivors


def test_reap_waits_out_a_gpu_rank_that_takes_seconds_to_exit_after_sigkill(tmp_path, monkeypatch):
    from hyperloom_common import proctree

    class _Clock:
        now = 0.0

        def monotonic(self):
            return self.now

        def sleep(self, seconds):
            self.now += seconds

    clock, killed_at = _Clock(), []
    child = process.spawn([sys.executable, "-c", "import time; time.sleep(600)"], dict(os.environ), tmp_path / "log")
    real_signal_tree = proctree.signal_tree

    def signal_tree(tree, sig):
        if sig == signal.SIGKILL:
            killed_at.append(clock.now)
            real_signal_tree(tree, sig)

    def running(pid):
        return not killed_at or clock.now < killed_at[0] + 8.0

    monkeypatch.setattr(proctree, "time", clock)
    monkeypatch.setattr(proctree, "signal_tree", signal_tree)
    monkeypatch.setattr(proctree, "running", running)
    monkeypatch.setattr(process, "running", running)

    outcome = child.reap()

    assert child.proc.pid in outcome.reaped and outcome.survivors == ()


def test_stop_without_a_pidfile_reaps_nothing(tmp_path):
    assert stop(tmp_path) == Reaped((), ())


# -- a started server's checkpoint is read alongside its boot; the reads end when the log says every rank has ended its
# weight loads (a draft's included, where the launch says how many it runs) or else when the boot ends, ready or not,
# and what they did, with why they stopped, is left in the round's run_dir.


class _Prefetch:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def stop(self, reason: str) -> None:
        self.calls.append(f"stop {reason}")

    def write_outcome(self, path: Path) -> None:
        self.calls.append(f"outcome {path.name}")


@pytest.fixture
def calls(monkeypatch) -> list[str]:
    seen: list[str] = []

    def start(model_path):
        seen.append(f"start {model_path}")
        return _Prefetch(seen)

    monkeypatch.setenv(WEIGHT_PREFETCH_ENV, "1")
    monkeypatch.setattr(server, "start_weight_prefetch", start)
    return seen


def test_the_checkpoint_is_read_while_the_server_boots_and_no_longer_once_it_is_ready(tmp_path, calls) -> None:
    rig = _Rig(tmp_path)
    config = rig.config("r1")
    lifecycle = rig.lifecycle(config)

    acquired = lifecycle.acquire()
    assert isinstance(acquired, Server)
    expected = [f"start {config.server.model_path}", "stop ready", f"outcome {WEIGHT_PREFETCH}"]
    assert calls == expected, "no load-end line: the reads end at ready, before the round"
    lifecycle.release()
    assert len(calls) == 3


def test_the_reads_end_when_the_server_dies_before_it_is_ready(tmp_path, calls) -> None:
    rig = _Rig(tmp_path, "exit")
    assert isinstance(rig.lifecycle(rig.config("r1")).acquire(), Stop)
    assert calls[1:] == ["stop boot_stopped", f"outcome {WEIGHT_PREFETCH}"]


def test_a_prefetch_that_is_off_changes_nothing(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(WEIGHT_PREFETCH_ENV, raising=False)
    rig = _Rig(tmp_path)
    lifecycle = rig.lifecycle(rig.config("r1"))
    assert isinstance(lifecycle.acquire(), Server)
    lifecycle.release()
    assert not (tmp_path / "r1" / WEIGHT_PREFETCH).exists(), "off: no prefetch, no record"


def test_a_prefetch_that_is_on_leaves_what_it_did_in_the_run_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(WEIGHT_PREFETCH_ENV, "1")
    rig = _Rig(tmp_path)
    config = rig.config("r1")
    lifecycle = rig.lifecycle(config)
    assert isinstance(lifecycle.acquire(), Server)
    lifecycle.release()

    record = json.loads((tmp_path / "r1" / WEIGHT_PREFETCH).read_text(encoding="utf-8"))
    assert record["model_dir"] == config.server.model_path
    assert record["skipped"] and record["read_bytes"] == 0 and record["unreadable"] == 0
    assert record["stopped_by"] == "ready" and record["stopped_at"]


def test_a_bad_prefetch_switch_refuses_the_round_before_its_server_starts(tmp_path, monkeypatch) -> None:
    """A boot round's server outlives the round, so a refusal after the spawn would leave it running unrecorded."""
    monkeypatch.setenv(WEIGHT_PREFETCH_ENV, "ture")
    spawned: list[object] = []
    monkeypatch.setattr(server, "spawn", lambda *args, **kwargs: spawned.append(args))
    rig = _Rig(tmp_path)
    with pytest.raises(EnvValueError, match=WEIGHT_PREFETCH_ENV):
        rig.lifecycle(rig.config("boot", LifecycleMode.BOOT)).acquire()
    assert spawned == []


_LOAD_END_LINE = "[2026-11-28 10:00:00 TP0] Load weight end. elapsed=600.00 s, type=DeepseekV4ForCausalLM"


def _loads_then_warms_up(rig: _Rig) -> None:
    """The fake server logs SGLang's load-end line, then warms up a while before it is ready."""
    loading = 'print("loading weights", flush=True)'
    script = _FAKE_SERVER.replace(loading, f"{loading}\nprint({_LOAD_END_LINE!r}, flush=True)\ntime.sleep(1.0)")
    assert script != _FAKE_SERVER
    (rig.tmp / "fake_server.py").write_text(script, encoding="utf-8")


def test_the_reads_end_when_the_main_weights_are_loaded_before_the_server_is_ready(tmp_path, calls) -> None:
    rig = _Rig(tmp_path)
    _loads_then_warms_up(rig)
    lifecycle = rig.lifecycle(rig.config("r1"))

    assert isinstance(lifecycle.acquire(), Server)
    assert calls[1:] == ["stop weights_loaded", "stop ready", f"outcome {WEIGHT_PREFETCH}"]
    lifecycle.release()


def test_the_record_names_the_load_end_as_what_stopped_the_reads(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(WEIGHT_PREFETCH_ENV, "1")
    rig = _Rig(tmp_path)
    _loads_then_warms_up(rig)
    lifecycle = rig.lifecycle(rig.config("r1"))
    assert isinstance(lifecycle.acquire(), Server)
    lifecycle.release()

    record = json.loads((tmp_path / "r1" / WEIGHT_PREFETCH).read_text(encoding="utf-8"))
    assert record["stopped_by"] == "weights_loaded", "the first stop's reason, not the later one at ready"


_WEIGHTS_LOADED = "weights_loaded"
_DRAFT_END_LINE = "[2026-11-28 10:10:00 TP0] Load weight end. elapsed=70.00 s, type=DeepseekV4ForCausalLMNextN"


def _loads_target_then_draft(rig: _Rig) -> None:
    """The fake server logs the target's load, pauses, logs the draft's load, then warms a while before it is ready."""
    loading = 'print("loading weights", flush=True)'
    steps = [
        "[2026-11-28 10:00:00 TP0] Load weight begin. avail mem=180.00 GB",
        _LOAD_END_LINE,
        None,
        "[2026-11-28 10:09:00 TP0] Load weight begin. avail mem=40.00 GB",
        None,
        _DRAFT_END_LINE,
        None,
    ]
    body = "\n".join("time.sleep(0.6)" if line is None else f"print({line!r}, flush=True)" for line in steps)
    script = _FAKE_SERVER.replace(loading, f"{loading}\n{body}")
    assert script != _FAKE_SERVER
    (rig.tmp / "fake_server.py").write_text(script, encoding="utf-8")


def _speculative(rig: _Rig, run: str, tmp_path: Path, architecture: str):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"architectures": [architecture]}), encoding="utf-8")
    config = rig.config(run)
    config = replace(config, server=replace(config.server, model_path=str(model)))
    launch = replace(
        rig.launch, argv=(*rig.launch.argv, "--speculative-algorithm", "EAGLE", "--speculative-num-steps", "3")
    )
    return rig.lifecycle(config, launch=launch)


@pytest.fixture
def stops(monkeypatch, tmp_path) -> list[str]:
    """Each stop's reason, and at a ``weights_loaded`` stop whether the server log held the draft's load end."""
    seen: list[str] = []

    class _Watching(_Prefetch):
        def stop(self, reason: str) -> None:
            if reason == _WEIGHTS_LOADED:
                log = (tmp_path / "r1" / "server.log").read_text(encoding="utf-8")
                reason = f"{reason} draft_logged={_DRAFT_END_LINE in log}"
            super().stop(reason)

    monkeypatch.setenv(WEIGHT_PREFETCH_ENV, "1")
    monkeypatch.setattr(server, "start_weight_prefetch", lambda model_path: _Watching(seen))
    return seen


def test_a_speculative_server_reads_until_its_draft_is_loaded(tmp_path, stops) -> None:
    rig = _Rig(tmp_path)
    _loads_target_then_draft(rig)
    lifecycle = _speculative(rig, "r1", tmp_path, "DeepseekV4ForCausalLM")

    assert isinstance(lifecycle.acquire(), Server)
    expected = [f"stop {_WEIGHTS_LOADED} draft_logged=True", "stop ready", f"outcome {WEIGHT_PREFETCH}"]
    assert stops == expected, "not at the target's end: once the draft's load ended, before ready"
    lifecycle.release()


def test_a_speculative_server_whose_draft_runners_are_not_known_reads_until_ready(tmp_path, calls) -> None:
    rig = _Rig(tmp_path)
    _loads_target_then_draft(rig)
    lifecycle = _speculative(rig, "r1", tmp_path, "MiMoV2ForCausalLM")

    assert isinstance(lifecycle.acquire(), Server)
    assert calls[1:] == ["stop ready", f"outcome {WEIGHT_PREFETCH}"], "no load end stops it: SGLang may add runners"
    lifecycle.release()
