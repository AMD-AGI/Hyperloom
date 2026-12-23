# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""_live_flags: the workspace's server_flags must reach the server.

The bug this pins: workspace.py seeds arbor/config.json with BOTH server_env
and server_flags, and the packs tell the agent that file is how the operating
point changes -- but only the env half was merged. An agent editing
server_flags changed nothing, silently, with the file on disk showing the edit
it believed had landed.

A cuda-graph campaign booked a class-A KEEP for landing --profiler-config and
found eight iterations later that /proc/<pid>/cmdline contained no such flag.
The larger cost is that every flag-valued lever was unreachable, including
--max-cudagraph-capture-size, the named fix for graph eviction at the capture
ceiling.
"""

from __future__ import annotations

import arbor.execute.bench as bench
import arbor.execute.workspace as workspace


def _with_workspace(monkeypatch, ws_cfg: dict) -> None:
    monkeypatch.setattr(workspace, "read_workspace_config", lambda container, wsroot: ws_cfg)


CFG = {"docker_container": "c", "workspace_root": "/w"}


def test_absent_key_keeps_static(monkeypatch):
    """No opinion in the workspace means the campaign's flags stand."""
    _with_workspace(monkeypatch, {})
    assert bench._live_flags({**CFG, "server_flags": "--a 1"}) == "--a 1"


def test_workspace_wins(monkeypatch):
    """The whole point: an agent's edit reaches the server."""
    _with_workspace(monkeypatch, {"server_flags": "--a 1 --b 2"})
    assert bench._live_flags({**CFG, "server_flags": "--a 1"}) == "--a 1 --b 2"


def test_explicit_empty_is_honoured(monkeypatch):
    """Deliberately clearing the flags is a decision, not a missing key."""
    _with_workspace(monkeypatch, {"server_flags": ""})
    assert bench._live_flags({**CFG, "server_flags": "--a 1"}) == ""


def test_no_container_falls_back_to_static(monkeypatch):
    """Without a container there is nothing to read; do not crash."""
    assert bench._live_flags({"server_flags": "--a 1"}) == "--a 1"


def test_missing_everywhere_is_empty_string(monkeypatch):
    _with_workspace(monkeypatch, {})
    assert bench._live_flags(CFG) == ""


def test_launch_cmd_uses_live_flags(monkeypatch):
    """The command BUILDER must use them too, not just its caller.

    The first cut of this fix resolved the flags in _start_server and then
    called _server_launch_cmd(config), which rebuilt them from the static
    config internally -- so the fix reached only an unrelated HiCache check.
    """
    from arbor.policy import claude_loop

    _with_workspace(monkeypatch, {"server_flags": "--from-workspace"})
    cmd = claude_loop._server_launch_cmd(
        {**CFG, "framework": "vllm", "model_path": "/m", "model_name": "m", "server_flags": "--from-static"}
    )
    assert "--from-workspace" in cmd
    assert "--from-static" not in cmd


def test_launch_cmd_accepts_resolved_flags(monkeypatch):
    """A caller that already resolved them avoids a second container read."""
    from arbor.policy import claude_loop

    def _boom(*a, **k):  # must not be called
        raise AssertionError("read_workspace_config called despite override")

    monkeypatch.setattr(workspace, "read_workspace_config", _boom)
    cmd = claude_loop._server_launch_cmd(
        {**CFG, "framework": "vllm", "model_path": "/m", "model_name": "m", "server_flags": "--from-static"},
        server_flags="--resolved",
        server_env={},
    )
    assert "--resolved" in cmd


def test_launch_cmd_carries_the_live_env(monkeypatch):
    """The server gets the env the arm claims, as `env K=V` in front of it.

    The command used to carry none, so the server ran on the container's own
    env while the baseline was launched with `-e server_env`.
    """
    from arbor.policy import claude_loop

    _with_workspace(monkeypatch, {"server_env": {"VLLM_X": "2", "B": "a b"}})
    cmd = claude_loop._server_launch_cmd(
        {
            **CFG,
            "framework": "vllm",
            "model_path": "/m",
            "model_name": "m",
            "server_env": {"VLLM_X": "1", "A": "1", "_note": "skip"},
        }
    )
    assert cmd.startswith("nohup env A=1 B='a b' VLLM_X=2 vllm serve /m ")
    assert "_note" not in cmd
