# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for ``multi_node/scripts/launch_infera_node.py``."""

from __future__ import annotations

import argparse
import contextlib
import shlex
import subprocess
import sys
import types
from dataclasses import replace

import pytest

from hyperloom.inference_optimizer.multi_node import pod_entrypoints
from inference_suite.multinode.commands import engine_commands
from inference_suite.multinode.nodes import parse_node_list
from inference_suite.multinode.record import Frontend, FrontendType, PdSourceKind, Role, RoleLaunch
from inference_suite.multinode.tests.builders import node_document, pd_launch


def _bundle() -> str:
    return pod_entrypoints.read_bundled_pod_python_script("launch_infera_node.py", pod_entrypoints.LAUNCHER_DEPS)


def _load_module():
    mod = types.ModuleType("launch_infera_node")
    exec(compile(_bundle(), "launch_infera_node_bundle.py", "exec"), mod.__dict__)
    return mod


@pytest.mark.parametrize(
    ("main", "deps"),
    [
        ("launch_infera_node.py", pod_entrypoints.LAUNCHER_DEPS),
        ("kernel_node_ops.py", pod_entrypoints.KERNEL_NODE_OPS_DEPS),
    ],
)
def test_bundled_ssh_pod_script_runs_standalone(tmp_path, main, deps):
    script = tmp_path / "pod_script"
    script.write_text(pod_entrypoints.read_bundled_pod_python_script(main, deps), encoding="utf-8")
    proc = subprocess.run([sys.executable, "-I", str(script), "--help"], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_build_sglang_cmd_uses_infera_engine():
    mod = _load_module()
    ns = type(
        "NS",
        (),
        {"model": "/models/x", "tp": 8, "nnodes": 2, "dist_init_port": 5000, "ep": 8, "extra_args": ""},
    )()
    cmd = mod._build_sglang_cmd(ns, node_rank=1, leader="10.0.0.1", advertise_host="10.0.0.2")
    assert cmd[0:3] == ["python3", "-m", "infera.engine.sglang"]
    assert "--discovery-backend" in cmd and "kubernetes" in cmd
    assert "--advertise-host" in cmd and "10.0.0.2" in cmd


def test_pod_launcher_and_pd_launch_build_the_same_infera_engine_command():
    worker = RoleLaunch(("w0", "w1"), 1, 8, args=("--mem-fraction-static", "0.8", "--attn-dp-size", "8"))
    launch = pd_launch({Role.WORKER: worker}, PdSourceKind.OPERATOR, frontend=Frontend(FrontendType.INFERA))
    nodes = parse_node_list(
        node_document(mode="aggregated", prefill=None, decode=None, worker=[{"host": "w0"}, {"host": "w1"}])
    )
    nodes = replace(nodes, frontend=FrontendType.INFERA, router="")
    mod = _load_module()
    args = argparse.Namespace(
        model=launch.model, tp=8, ep=1, nnodes=2, dist_init_port=5000, extra_args=shlex.join(worker.args)
    )
    for command in engine_commands(launch, nodes, Role.WORKER):
        pod = mod._build_sglang_cmd(args, node_rank=command.rank, leader="w0", advertise_host=command.host)
        assert shlex.split(command.command) == pod


def test_build_vllm_cmd_uses_infera_engine():
    mod = _load_module()
    ns = type(
        "NS",
        (),
        {"model": "/models/x", "tp": 8, "ep": 1, "extra_args": ""},
    )()
    cmd = mod._build_vllm_cmd(ns, advertise_host="10.0.0.3")
    assert cmd[0:3] == ["python3", "-m", "infera.engine.vllm"]
    assert "--model-path" in cmd
    assert "--advertise-host" in cmd and "10.0.0.3" in cmd


def _sglang_cmd(extra_args: str) -> list[str]:
    ns = type(
        "NS",
        (),
        {"model": "/models/x", "tp": 8, "nnodes": 1, "dist_init_port": 5000, "ep": 8, "extra_args": extra_args},
    )()
    return _load_module()._build_sglang_cmd(ns, node_rank=0, leader="10.0.0.1", advertise_host="10.0.0.2")


def test_build_sglang_cmd_autofills_the_attention_dp_size_for_dp_lm_head():
    cmd = _sglang_cmd("--enable-dp-lm-head")
    assert cmd[cmd.index("--attn-dp-size") + 1] == "8"
    assert "--dp-size" not in cmd and "--enable-dp-attention" not in cmd


@pytest.mark.parametrize(
    ("extra_args", "size"),
    [
        ("--enable-dp-attention", "8"),
        ("--enable-dp-attention --enable-dp-lm-head", "8"),
        ("--dp-size 8 --enable-dp-attention --enable-dp-lm-head", "8"),
        ("--enable-dp-attention --dp-size=4", "4"),
        ("--data-parallel-size 2 --enable-dp-attention", "2"),
        ("--enable-dp-attention --attn-dp-size 4", "4"),
    ],
)
def test_build_sglang_cmd_rewrites_the_pre_1_0_dp_attention_spelling(extra_args, size):
    cmd = _sglang_cmd(extra_args)
    assert cmd.count("--attn-dp-size") == 1 and cmd[cmd.index("--attn-dp-size") + 1] == size
    assert "--enable-dp-attention" not in cmd and "--dp-size" not in cmd and "--data-parallel-size" not in cmd
    assert "--enable-dp-lm-head" in cmd or "lm-head" not in extra_args


def test_build_sglang_cmd_keeps_a_dp_size_that_is_not_dp_attention():
    cmd = _sglang_cmd("--dp-size 2")
    assert cmd[cmd.index("--dp-size") + 1] == "2" and "--attn-dp-size" not in cmd


@pytest.mark.parametrize("spelling", ["--attn-dp-size", "--attention-data-parallel-size"])
def test_build_sglang_cmd_respects_an_explicit_attention_dp_size(spelling):
    cmd = _sglang_cmd(f"--enable-dp-lm-head {spelling} 4")
    assert cmd.count(spelling) == 1 and "--attn-dp-size" not in cmd[cmd.index(spelling) + 1 :]
    assert cmd[cmd.index(spelling) + 1] == "4"
    assert "--dp-size" not in cmd


def test_build_sglang_cmd_injects_skip_server_warmup_for_pd_leg():
    # PD warmup can hang until SGLANG_WARMUP_TIMEOUT; the launcher skips it for PD-disaggregated legs.
    mod = _load_module()
    pd_ns = type(
        "NS",
        (),
        {
            "model": "/models/x",
            "tp": 8,
            "nnodes": 1,
            "dist_init_port": 5000,
            "ep": 8,
            "extra_args": "--disaggregation-mode decode",
        },
    )()
    pd_cmd = mod._build_sglang_cmd(pd_ns, node_rank=0, leader="l", advertise_host="h")
    assert pd_cmd.count("--skip-server-warmup") == 1

    agg_ns = type(
        "NS",
        (),
        {"model": "/models/x", "tp": 8, "nnodes": 1, "dist_init_port": 5000, "ep": 8, "extra_args": ""},
    )()
    agg_cmd = mod._build_sglang_cmd(agg_ns, node_rank=0, leader="l", advertise_host="h")
    assert "--skip-server-warmup" not in agg_cmd


def test_build_sglang_cmd_skip_warmup_not_duplicated():
    mod = _load_module()
    ns = type(
        "NS",
        (),
        {
            "model": "/models/x",
            "tp": 8,
            "nnodes": 1,
            "dist_init_port": 5000,
            "ep": 8,
            "extra_args": "--skip-server-warmup --mem-fraction-static 0.8",
        },
    )()
    cmd = mod._build_sglang_cmd(ns, node_rank=0, leader="l", advertise_host="h")
    assert cmd.count("--skip-server-warmup") == 1


def test_build_sglang_cmd_no_dp_size_without_dp_attention():
    # No DP-attention flag => no --dp-size injection.
    mod = _load_module()
    ns = type(
        "NS",
        (),
        {
            "model": "/models/x",
            "tp": 8,
            "nnodes": 1,
            "dist_init_port": 5000,
            "ep": 8,
            "extra_args": "--mem-fraction-static 0.8",
        },
    )()
    cmd = mod._build_sglang_cmd(ns, node_rank=0, leader="10.0.0.1", advertise_host="10.0.0.2")
    assert "--dp-size" not in cmd


def test_ray_start_runs_detached_from_the_launcher(monkeypatch):
    """``ray start`` gets its own session and no pipe of the launcher's, so its daemons neither pin the launcher's
    process group nor hold a pipe a reader waits on."""
    mod = _load_module()
    seen: list[tuple[list[str], dict]] = []

    def _fake_run(cmd, **kwargs):
        seen.append((cmd, kwargs))
        kwargs["stderr"].write("started head\n")
        return subprocess.CompletedProcess(cmd, 0)

    logged: list[str] = []
    monkeypatch.setattr(mod.subprocess, "run", _fake_run)
    monkeypatch.setattr(mod, "_log", logged.append)

    mod._ray_start("head", "10.0.0.1", {"PATH": "/usr/bin"})

    ((cmd, kwargs),) = seen
    assert cmd[:2] == ["/bin/bash", "-lc"] and cmd[2].startswith("ray start --head ")
    assert kwargs["start_new_session"] is True
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert "capture_output" not in kwargs
    assert kwargs["stdout"] is not subprocess.PIPE and kwargs["stderr"] is not subprocess.PIPE
    assert logged == ["ray start (head) rc=0 started head"]


def test_ray_start_real_daemon_leaves_the_launcher_group(monkeypatch, tmp_path):
    """With the launcher's real kwargs, a stand-in daemon lands outside its group and does not block the call."""
    import os
    import signal
    import threading

    mod = _load_module()
    pid_file = tmp_path / "daemon.pid"
    real_run = subprocess.run

    def _stand_in(cmd, **kwargs):
        # Same kwargs the launcher passes; only the command is a harmless stand-in for `ray start`.
        script = f"sleep 60 & echo $! > {pid_file}; echo stand-in >&2"
        return real_run(["/bin/bash", "-c", script], **kwargs)

    monkeypatch.setattr(mod.subprocess, "run", _stand_in)
    monkeypatch.setattr(mod, "_log", lambda msg: None)
    worker = threading.Thread(target=mod._ray_start, args=("head", "10.0.0.1", dict(os.environ)), daemon=True)
    worker.start()
    try:
        worker.join(timeout=20)
        assert not worker.is_alive(), "_ray_start blocked on a pipe the daemon inherited"
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert os.getpgid(pid) != os.getpgid(0)
        assert os.getsid(pid) != os.getsid(0)
    finally:
        if pid_file.is_file():
            # The stand-in daemon may already have exited; only a live one needs killing.
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pid_file.read_text(encoding="utf-8").strip()), signal.SIGKILL)
        worker.join(timeout=5)


def test_term_then_kill_waits_for_the_whole_process_group(monkeypatch):
    """A port holder that exits on SIGTERM is not enough: the reaper waits until its process group is gone."""
    mod = _load_module()
    group_checks = []

    def fake_killpg(pgid, sig):
        if sig == 0:
            group_checks.append(pgid)
            if len(group_checks) >= 3:
                raise ProcessLookupError

    monkeypatch.setattr(mod.os, "kill", lambda pid, sig: None)
    monkeypatch.setattr(mod.os, "killpg", fake_killpg)
    monkeypatch.setattr(mod, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)

    assert mod._term_then_kill([4242], 1.0, pgid=4242) == []
    assert len(group_checks) >= 3
    assert not mod._group_alive(4242)
    assert not mod._group_alive(None)
