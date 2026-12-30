# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A profile test under ruppell in the local backend, against a stubbed ``run_grid`` and a stand-in for the serving
Python, which answers ``-m ruppell build`` and ``env`` as ruppell does: what the server is launched with, and that the
profile is taken with the PyTorch profiler, on the point as it was, whenever ruppell's attempt fails."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
import yaml

from hyperloom.measure import local, ruppell_profile
from hyperloom.measure.tests.test_boot_watch import TUNING_SERVER, _ServerGrid
from hyperloom.measure.tests.test_local_backend import _call, _Grid, _run, grid  # noqa: F401 (fixture)
from inference_suite.contracts import RunLayout

_PYTHON = """#!/bin/sh
shift 2
if [ "$1" = "$FAILS" ]; then echo "a line before" >&2; echo "no ROCm with a HIP compiler found" >&2; exit 2; fi
if [ "$1" = build ]; then mkdir -p "$RUPPELL_BUILD"; [ -n "$NO_TORCH" ] || touch "$RUPPELL_BUILD/libruppell_cpu_ops.so"; fi
[ "$1" = build ] || echo "{\\"set\\": {\\"PYTHONPATH\\": \\"/early:$PYTHONPATH\\", \\"RUPPELL_OUT\\": \\"$4\\"}, \\"unset\\": []}"
"""
BY_RUPPELL, BY_PYTORCH = "ran under ruppell", "ran under the PyTorch profiler, not ruppell: "


@pytest.fixture
def point(tmp_path, monkeypatch) -> Any:
    """Writes a profile point whose server runs with the stand-in interpreter."""
    python = tmp_path / "python3"
    python.write_text(_PYTHON)
    python.chmod(0o755)
    monkeypatch.setenv("PYTHONPATH", "/host/vllm")

    def write(framework: str = "sglang", agentx: int = 0, **envs: str) -> Path:
        envs = {"HYPERLOOM_FRAMEWORK_PYTHON": str(python), **envs}
        bench: dict[str, Any] = {"framework": framework, "profiler": {"torch_profiler": {"enabled": True}}}
        if agentx:
            bench["profiler"]["torch_profiler"] |= {"num_steps": agentx, "detailed_annotations": True}
            bench["envs"] = {"CONC": 4, "RUN_EVAL": "false"}
            bench["agentx"] = {"launch_overrides": {"version": 1, "env": envs, "append_args": []}}
            bench["workload_kind"] = "agentx"
        else:
            bench["envs"] = {"TP": 1, "CONC": 4, "RUN_EVAL": "false", "PROFILE": "1", **envs}
        path = tmp_path / "profile.yaml"
        path.write_text(yaml.safe_dump({"benchmark": bench}))
        return path

    return write


def _rounds(grid: _Grid, monkeypatch, *rounds: Any) -> None:
    """What each round leaves: a trace for ``None``, else the fields of its result, and what they are called with."""
    queue, original = list(rounds), _Grid.__call__

    async def call(self, **kwargs):
        left = queue.pop(0)
        left = left(self.configs, kwargs) if callable(left) else left
        result = grid.result("test", **(left or {}))
        if left is None:
            traces = RunLayout(Path(result.workspace)).profile_torch_trace
            traces.mkdir(parents=True, exist_ok=True)
            (traces / "rank0.pt.trace.json.gz").write_bytes(b"trace")
        self.answers["test"] = result
        self.timeouts = [*getattr(self, "timeouts", ()), int(os.environ["HYPERLOOM_BENCHMARK_TIMEOUT_SEC"])]
        return await original(self, **kwargs)

    monkeypatch.setattr(_Grid, "__call__", call)


def test_the_server_is_launched_under_ruppell_and_the_result_says_so(grid, point, tmp_path, monkeypatch):
    _rounds(grid, monkeypatch, None)
    profile = point(EXTRA_SGLANG_ARGS="--enable-profile-cuda-graph --tp 1", PYTHONPATH="/farm")

    outcome = _run(_call(tmp_path, profile, kind="profile"))

    (config,) = grid.configs
    envs = config["benchmark"]["envs"]
    assert (envs["RUPPELL_SGLANG"], envs["RUPPELL_TORCH_PROFILER"]) == ("1", "1")
    assert envs["PYTHONPATH"] == f"/early:{ruppell_profile.source() / 'python'}:/farm"
    assert envs["EXTRA_SGLANG_ARGS"] == "--tp 1", "SGLang would run the PyTorch profiler over its captures"
    assert not Path(envs["RUPPELL_OUT"]).parent.exists(), "the build and the records end with the test"
    assert (outcome.returncode, outcome.notes) == (0, (BY_RUPPELL,))
    assert (tmp_path / "out" / "profile" / "torch_trace" / "rank0.pt.trace.json.gz").is_file()


def test_a_server_keeps_the_import_path_it_inherits(grid, point, tmp_path, monkeypatch):
    _rounds(grid, monkeypatch, None)
    _run(_call(tmp_path, point("vllm"), kind="profile"))

    envs = grid.configs[0]["benchmark"]["envs"]
    assert envs["RUPPELL_VLLM"] == "1" and envs["PYTHONPATH"].endswith("/python:/host/vllm")


@pytest.mark.parametrize(("asked", "steps", "sample"), [(128, 4096, ("1/64", "prefill,mixed")), (64, 64, (None, None))])
def test_an_agentx_replay_is_sampled_over_a_long_window_unless_its_point_names_one(
    grid, point, tmp_path, monkeypatch, asked, steps, sample
):
    _rounds(grid, monkeypatch, {"status": "failed", "returncode": 1, "error": "the server exited"}, None)
    profile = point(agentx=asked)
    own = yaml.safe_load(profile.read_text())["benchmark"]
    outcome = _run(_call(tmp_path, profile, kind="profile"))

    bench, second = (config["benchmark"] for config in grid.configs)
    envs = bench["agentx"]["launch_overrides"]["env"]
    assert envs["RUPPELL_SGLANG"] == "1" and not any(name.startswith("RUPPELL") for name in bench["envs"])
    window = bench["profiler"]["torch_profiler"]
    assert (window["num_steps"], envs.get("RUPPELL_DETAIL"), envs.get("RUPPELL_DETAIL_KINDS")) == (steps, *sample)
    assert window["detailed_annotations"] is False, "it is what turns SGLang's capture profile on"
    assert second == own, "the PyTorch profiler gets the point's own window"
    assert outcome.notes == (BY_PYTORCH + "the server exited",)


@pytest.mark.parametrize(
    ("envs", "why"),
    [
        ({"FAILS": "build"}, "ruppell build exited 2: no ROCm with a HIP compiler found"),
        ({"FAILS": "env"}, "ruppell env exited 2: no ROCm with a HIP compiler found"),
        ({"NO_TORCH": "1"}, "ruppell build: no libruppell_cpu_ops.so, so no kernel would have its shapes"),
        (
            {"HYPERLOOM_FRAMEWORK_PYTHON": "/no/python"},
            "ruppell build: [Errno 2] No such file or directory: '/no/python'",
        ),
    ],
)
def test_where_ruppell_cannot_be_used_the_pytorch_profiler_takes_the_profile(
    grid,
    point,
    tmp_path,
    monkeypatch,
    envs,
    why,
):
    _rounds(grid, monkeypatch, None)
    profile = point(**envs)
    own = yaml.safe_load(profile.read_text())

    outcome = _run(_call(tmp_path, profile, kind="profile"))

    assert grid.configs == [own], "one server, launched from the point as it is"
    assert (outcome.returncode, outcome.notes) == (0, (BY_PYTORCH + why,))


def _mismatch(configs, kwargs) -> dict[str, Any]:
    config = yaml.safe_load(Path(kwargs["recipe"].base_yaml_path).read_text())
    records = Path(config["benchmark"]["envs"]["RUPPELL_OUT"])
    records.mkdir()
    (records / "adapter_not_active-host-1.json").write_text(json.dumps({"problems": ["run_batch: missing"]}))
    return {"status": "failed", "returncode": 1, "error": "the server exited"}


@pytest.mark.parametrize(
    ("first", "why"),
    [
        ({"status": "failed", "returncode": 1, "error": "the server exited\nmore"}, "the server exited"),
        (_mismatch, "its hooks do not match: run_batch: missing"),
        ({}, "the profiled round left no trace file"),
    ],
)
def test_an_attempt_that_failed_is_followed_by_one_with_the_pytorch_profiler(
    grid,
    point,
    tmp_path,
    monkeypatch,
    first,
    why,
):
    log = tmp_path / "server.log"
    log.write_text("Segmentation fault\n")

    def left(configs, kwargs):
        (tmp_path / "ws" / "test").mkdir(parents=True)
        (tmp_path / "ws" / "test" / "half_written.json").touch()
        return {**(first(configs, kwargs) if callable(first) else first), "server_log_path": str(log)}

    _rounds(grid, monkeypatch, left, None)
    profile = point()
    own = yaml.safe_load(profile.read_text())
    outcome = _run(_call(tmp_path, profile, kind="profile"))

    assert len(grid.configs) == 2 and grid.configs[1] == own
    assert (outcome.returncode, outcome.notes) == (0, (BY_PYTORCH + why,))
    assert (tmp_path / "out" / "ruppell_attempt.log").read_text() == "Segmentation fault\n"
    assert not (tmp_path / "ws" / "test" / "half_written.json").exists(), "the bundle carries one attempt's round"


@pytest.mark.parametrize(("spent", "left"), [(300, range(590, 601)), (2000, range(1, 2))])
def test_the_second_attempt_has_the_time_that_is_left(grid, point, tmp_path, monkeypatch, spent, left):
    now, real = [0.0], local.time.monotonic
    monkeypatch.setattr(local.time, "monotonic", lambda: real() + now[0])

    def fail(configs, kwargs):
        now[0] = spent
        return {"status": "failed", "returncode": 1, "error": "the server exited"}

    _rounds(grid, monkeypatch, fail, None)
    _run(_call(tmp_path, point(), kind="profile", timeout_sec=900))

    first, second = grid.timeouts
    assert first == 900 and second in left


@pytest.mark.parametrize(
    ("before", "note"),
    [
        ((), BY_RUPPELL),
        (({"status": "failed", "returncode": 1, "error": "the server exited"},), BY_PYTORCH + "the server exited"),
    ],
)
def test_an_attempt_that_timed_out_is_not_run_again_and_says_what_it_ran_under(
    grid, point, tmp_path, monkeypatch, before, note
):
    _rounds(grid, monkeypatch, *before, {"status": "failed", "error_class": "round_timeout"})
    with pytest.raises(local.MeasurementTimeout) as raised:
        _run(_call(tmp_path, point(), kind="profile"))
    assert len(grid.configs) == len(before) + 1 and raised.value.notes == (note,)


def test_a_server_not_ready_in_time_under_ruppell_is_the_profilers_failure(point, tmp_path, monkeypatch):
    monkeypatch.setattr(local, "run_grid", servers := _ServerGrid(TUNING_SERVER))

    outcome = _run(_call(tmp_path, point(), kind="profile", timeout_sec=4))

    assert (outcome.failure_class, outcome.notes, len(servers.rounds)) == ("infra", (BY_RUPPELL,), 1)
    assert outcome.failure_reason.startswith("profiler_hung: the server was not ready within 2s of the 4s")


@pytest.mark.parametrize(("framework", "setting"), [("sglang", "pytorch"), ("atom", None)])
def test_a_framework_ruppell_does_not_know_or_an_operator_who_says_so_gets_the_pytorch_profiler(
    grid,
    point,
    tmp_path,
    monkeypatch,
    framework,
    setting,
):
    if setting:
        monkeypatch.setenv(ruppell_profile.PROFILER_ENV, setting)
    _rounds(grid, monkeypatch, None)
    profile = point(framework)
    own = yaml.safe_load(profile.read_text())

    outcome = _run(_call(tmp_path, profile, kind="profile"))

    assert grid.configs == [own] and outcome.notes == ()
