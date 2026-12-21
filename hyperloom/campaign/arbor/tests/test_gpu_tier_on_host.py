# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The GPU tier's own helpers on a config that serves on ``@host`` (arbor/tests/gpu), on CPU.

In a pod there is no docker: the pod is the container, and the tier runs on a component-mode config on ``@host``.
Three of its tests could not: two called ``docker exec`` themselves (``FileNotFoundError: 'docker'``), and the arm
check was taken without the PID file (``unknown: no container to read the server from``). The tier is skipped on CPU,
so its helpers are held here: no GPU, no server, no docker.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from arbor.execute import workspace
from arbor.execute.workspace import HOST
from arbor.tests.gpu import test_gpu_control, test_gpu_rocm_smi, test_gpu_smoke

linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc")


def test_the_control_test_s_own_commands_go_where_the_workspace_lives(monkeypatch):
    ran = []

    def run(argv, **kw):
        ran.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, "said\n", "")

    monkeypatch.setattr(workspace.subprocess, "run", run)
    assert test_gpu_control._in(HOST, "echo said") == "said\n"
    assert test_gpu_control._in("ci_1_srv", "echo said") == "said\n"
    assert ran == [["bash", "-c", "echo said"], ["docker", "exec", "ci_1_srv", "bash", "-c", "echo said"]], (
        "on @host no docker is called; in a container the command is docker exec, as before"
    )


def test_the_image_s_rocm_smi_test_is_skipped_on_host_before_any_docker_call(tmp_path, monkeypatch):
    config = tmp_path / "smoke.json"
    config.write_text(json.dumps({"docker_container": HOST}))
    monkeypatch.setattr(test_gpu_rocm_smi, "CONFIG", str(config))
    monkeypatch.setattr(test_gpu_rocm_smi.subprocess, "run", lambda *a, **k: pytest.fail(f"it ran {a[0]}"))
    with pytest.raises(pytest.skip.Exception, match="@host"):
        test_gpu_rocm_smi.test_the_image_s_rocm_smi_reads_as_arbor_reads_it(monkeypatch)


@linux
def test_the_arm_check_on_host_reads_the_process_of_the_launch_s_pid_file(tmp_path, monkeypatch):
    """The server here is a stand-in: a process whose command line holds the flags the config claims."""
    from arbor import component

    config = {
        "mode": "component",
        "component": {"host": "a-pod", "seconds": 36000},
        "docker_container": HOST,
        "framework": "sglang",
        "session_root": str(tmp_path / "session"),
        "server_flags": "--tp 1 --port 31778",
        "server_env": {},
    }
    assert component.server_on_host(config)
    pid_file, log = component.server_paths(component.session_root(config))
    pid_file.parent.mkdir(parents=True)
    log.write_text("the server's log\n")
    server = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "--tp", "1", "--port", "31778"])
    try:
        pid_file.write_text(f"{server.pid}\n")
        ok = test_gpu_smoke._arm(config, tmp_path / "ok")
        assert ok["status"] == "ok", ok
        assert (tmp_path / "ok" / "effective_config.json").is_file()
        assert (tmp_path / "ok" / "server.log").read_text() == "the server's log\n", "the session's log, not /tmp's"
        lacking = test_gpu_smoke._arm(dict(config, server_flags="--tp 1 --port 31778 --not-there 1"), tmp_path / "no")
        assert lacking["status"] == "mismatch" and lacking["missing_flags"] == ["--not-there"]
        # Taken the standalone way, a server on @host cannot be read at all: what the tier's test did.
        from arbor.measure import armcheck

        assert armcheck.check(config, tmp_path / "old")["reason"] == "no container to read the server from"
    finally:
        server.kill()
        server.wait()
    # A standalone config is read in its container, as before: no PID file is given.
    seen = []
    monkeypatch.setattr(test_gpu_smoke.armcheck, "check", lambda config, where, **kw: seen.append(kw) or {})
    standalone = {"docker_container": "ci_1_srv", "framework": "sglang", "server_flags": "--tp 1"}
    test_gpu_smoke._arm(standalone, tmp_path / "s")
    assert not component.server_on_host(standalone) and seen == [{}]
