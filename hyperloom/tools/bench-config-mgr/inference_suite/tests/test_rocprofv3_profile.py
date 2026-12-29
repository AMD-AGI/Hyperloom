# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for rocprofv3 wrapper profiling on native llama-server rounds."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from inference_suite.contracts.config import ProfileConfig
from inference_suite.contracts.launch import LaunchError
from inference_suite.contracts.layout import ROCPROF_TRACE_DIR, RunLayout
from inference_suite.frameworks import Framework, framework_facts
from inference_suite.profile import fixed_window
from inference_suite.profile.inject import (
    is_wrapper_profiler,
    make_trace_dirs,
    profiler_layer,
    settle_traces,
    wrap_server_argv,
)
from inference_suite.runtime.phases import Phase, PhaseClock


def test_llamacpp_facts_and_layout_expose_rocprofv3_wrapper(tmp_path: Path) -> None:
    facts = framework_facts(Framework.LLAMACPP)
    assert facts.profiler is not None
    assert facts.profiler.wrapper == "rocprofv3"
    assert is_wrapper_profiler(Framework.LLAMACPP) is True
    assert is_wrapper_profiler(Framework.VLLM) is False

    layout = RunLayout(tmp_path)
    make_trace_dirs(layout)
    wrap_server_argv(("llama-server",), Framework.LLAMACPP, layout, rocprof_bin="/opt/rocm/bin/rocprofv3")
    assert layout.profile_rocprof_trace.is_dir()
    csv_file = layout.profile_rocprof_trace / "1234_kernel_trace.csv"
    csv_file.write_text("Kernel_Name,Start_Timestamp,End_Timestamp\n", encoding="utf-8")
    settled = settle_traces(layout)
    assert f"profile/{ROCPROF_TRACE_DIR}" in settled


def test_wrap_server_argv_wraps_llamacpp_and_refuses_missing_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = RunLayout(tmp_path)
    argv = ("llama-server", "-m", "/models/qwen.gguf", "--port", "8080")

    wrapped = wrap_server_argv(argv, Framework.LLAMACPP, layout, rocprof_bin="/opt/rocm/bin/rocprofv3")
    assert wrapped[:6] == (
        "/opt/rocm/bin/rocprofv3",
        "--kernel-trace",
        "--output-format",
        "csv",
        "--output-directory",
        str(layout.profile_rocprof_trace),
    )
    assert wrapped[6] == "--"
    assert wrapped[7:] == argv

    # Non-wrapper frameworks are returned unchanged.
    assert wrap_server_argv(argv, Framework.VLLM, layout, rocprof_bin="/opt/rocm/bin/rocprofv3") == argv

    monkeypatch.setattr("inference_suite.profile.inject._resolve_rocprofv3", lambda _bin=None, env=None: None)
    with pytest.raises(LaunchError, match="rocprofv3 not found"):
        wrap_server_argv(argv, Framework.LLAMACPP, layout)


def test_resolve_rocprofv3_prefers_rocm_path_then_path(tmp_path: Path) -> None:
    rocm_bin = tmp_path / "rocm_sdk" / "bin"
    rocm_bin.mkdir(parents=True)
    rocm_prof = rocm_bin / "rocprofv3"
    rocm_prof.write_text("#!/bin/sh\n", encoding="utf-8")
    rocm_prof.chmod(0o755)

    path_bin = tmp_path / "usr_bin"
    path_bin.mkdir(parents=True)
    path_prof = path_bin / "rocprofv3"
    path_prof.write_text("#!/bin/sh\n", encoding="utf-8")
    path_prof.chmod(0o755)

    layout = RunLayout(tmp_path / "run")
    wrapped = wrap_server_argv(
        ("llama-server",),
        Framework.LLAMACPP,
        layout,
        env={"ROCM_PATH": str(tmp_path / "rocm_sdk"), "PATH": str(path_bin)},
    )
    assert wrapped[0] == str(rocm_prof)

    wrapped_from_path = wrap_server_argv(
        ("llama-server",),
        Framework.LLAMACPP,
        layout,
        env={"PATH": str(path_bin)},
    )
    assert wrapped_from_path[0] == str(path_prof)


def test_profiled_and_unprofiled_llamacpp_launches_have_different_server_digests(tmp_path: Path) -> None:
    from dataclasses import replace

    from inference_suite.contracts.base_launch import (
        BaseLaunch,
        ClientLaunch,
        ImageFacts,
        LaunchModel,
        LaunchPoint,
        LaunchQuery,
        LaunchSource,
        SourceKind,
        Topology,
        VersionBasis,
        Workload,
    )
    from inference_suite.contracts.launch import FrameworkCheck, Launch, LaunchArg, LayerSource, ToolPins, VersionCheck

    base = BaseLaunch(
        query=LaunchQuery(
            model_id="Qwen/Qwen3.5-35B-A3B",
            framework=Framework.LLAMACPP.value,
            board="r9700",
            workload=Workload.FIXED,
            concurrencies=(15,),
            isl=512,
            osl=128,
        ),
        source=LaunchSource(
            kind=SourceKind.USER_FILE, path="reference_launch.sh", files={"reference_launch.sh": "c" * 64}
        ),
        point=LaunchPoint(conc=15, exact=True),
        image=ImageFacts(run=None, recipe=None, framework_version=None, version_basis=VersionBasis.NOT_APPLICABLE),
        framework=Framework.LLAMACPP.value,
        entrypoint=("llama-server",),
        model=LaunchModel("Qwen/Qwen3.5-35B-A3B"),
        topology=Topology(tp=1),
        args=("-ngl", "99"),
        env={},
        client=ClientLaunch(tool="inferencex", commit="d" * 40),
        resolved_unix=1_700_000_000,
    )
    unprofiled = Launch(
        base=base,
        config_sha256="1" * 64,
        entrypoint=("llama-server",),
        args=(LaunchArg("-m", ("/models/qwen.gguf",), LayerSource.GUARD),),
        env_sources=(),
        framework=FrameworkCheck(
            name=Framework.LLAMACPP,
            installed_version="1.0.0",
            python="/usr/bin/python3",
            recipe_min_version=None,
            version_check=VersionCheck.NOT_APPLICABLE,
        ),
        tools=ToolPins(staging_manifest_sha256="a" * 64, pins={"inferencex": "b" * 40}),
    )
    wrapped_entry = wrap_server_argv(
        unprofiled.entrypoint, Framework.LLAMACPP, RunLayout(tmp_path), rocprof_bin="/opt/rocm/bin/rocprofv3"
    )
    profiled = replace(unprofiled, entrypoint=wrapped_entry)
    assert profiled.argv[-3:] == ("llama-server", "-m", "/models/qwen.gguf")
    assert replace(unprofiled, client=None, eval=None).digest() != replace(profiled, client=None, eval=None).digest()


def test_profiler_layer_returns_empty_delta_for_wrapper_profiler(tmp_path: Path) -> None:
    cfg = SimpleNamespace(
        profile=ProfileConfig(enabled=True),
        paths=SimpleNamespace(run_dir=str(tmp_path)),
    )
    delta = profiler_layer(cfg, Framework.LLAMACPP)
    assert delta is not None
    assert delta.args_add == ()
    assert delta.env_set == {}


def test_fixed_window_skips_http_requests_for_wrapper_profiler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_args, **_kwargs):
        raise AssertionError("wrapper profiler must not issue /start_profile or /stop_profile HTTP requests")

    monkeypatch.setattr(fixed_window, "server_request", _boom)
    marks: list[Phase] = []
    clock = PhaseClock((lambda phase, _mono: marks.append(phase),))
    window = fixed_window.FixedWindow(ProfileConfig(enabled=True), Framework.LLAMACPP, "http://127.0.0.1:8080", clock)

    open_error = window.open()
    assert open_error is None
    window.close()
    capture = window.finish(RunLayout(tmp_path))

    assert capture.error is None
    assert capture.window_open_unix is not None
    assert capture.window_close_unix is not None
    assert capture.window_close_unix >= capture.window_open_unix
    assert capture.window_open_boottime_ns is not None
    assert capture.window_close_boottime_ns is not None
    assert capture.window_close_boottime_ns >= capture.window_open_boottime_ns
    assert marks == [Phase.PROFILE_OPEN, Phase.PROFILE_CLOSE]
    written = json.loads(RunLayout(tmp_path).profile_capture.read_text(encoding="utf-8"))
    assert written["window_open_unix"] == capture.window_open_unix
    assert written["window_open_boottime_ns"] == capture.window_open_boottime_ns


def test_server_release_drains_single_sigterm_longer_than_five_seconds(tmp_path: Path) -> None:
    """A rocprofv3-wrapped server flushing for >5 s after SIGTERM must finish cleanly on one SIGTERM."""
    import sys

    from inference_suite.contracts.config import Deadlines, LifecycleMode
    from inference_suite.runtime.process import spawn
    from inference_suite.runtime.server import ServerLaunch, ServerLifecycle

    marker = tmp_path / "flushed.txt"
    ready = tmp_path / "ready.txt"
    script = (
        "import pathlib, signal, sys, time\n"
        f"ready = pathlib.Path({str(ready)!r})\n"
        f"marker = pathlib.Path({str(marker)!r})\n"
        "terms = 0\n"
        "def on_term(_sig, _frame):\n"
        "    global terms\n"
        "    terms += 1\n"
        "    if terms > 1:\n"
        "        sys.exit(99)\n"
        "signal.signal(signal.SIGTERM, on_term)\n"
        "ready.write_text('ready', encoding='utf-8')\n"
        "while terms == 0:\n"
        "    time.sleep(0.05)\n"
        "time.sleep(5.5)\n"
        "marker.write_text(f'terms={terms}', encoding='utf-8')\n"
        "sys.exit(0)\n"
    )
    cfg = SimpleNamespace(
        paths=SimpleNamespace(run_dir=str(tmp_path)),
        lifecycle=SimpleNamespace(mode=LifecycleMode.OWN, pid_dir=None),
        server=SimpleNamespace(host="127.0.0.1", port=18080, served_model_name="m", model_path="/m"),
        deadlines=Deadlines(boot_sec=60.0, round_sec=60.0, eval_sec=60.0, silence_sec=60.0),
    )
    launch = ServerLaunch((sys.executable, "-c", script), {}, Framework.LLAMACPP.name, "digest")
    lifecycle = ServerLifecycle(cfg, launch, PhaseClock(()), lambda: False)
    lifecycle._spawned = spawn(launch.argv, {}, tmp_path / "server.log")

    deadline = __import__("time").monotonic() + 5.0
    while not ready.exists() and __import__("time").monotonic() < deadline:
        __import__("time").sleep(0.05)
    assert ready.exists()

    released = lifecycle.release(drain_timeout_sec=15.0)
    assert released.teardown is None
    assert released.returncode == 0
    assert marker.read_text(encoding="utf-8") == "terms=1"
