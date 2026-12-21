# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The control round trip on a real server (E3): a change that broke serving, then the control.

When an iteration's server fails, the loop runs a control (``claude_loop._control``): it stops the candidate's
server, notes the change, restores the kept tree (``kept.restore``), serves it again and asks it for one token. A
pass blames the change, a fail the node. On the CPU suite every server call is a stub; here the server is real:

1. the kept tree is a git workspace whose ``arbor/config.json`` serves (the flags Arbor reads from the workspace);
2. a candidate commits a flag the server refuses, and its server does not come up;
3. the control restores the kept tree, its server comes up and answers: ``pass``, the workspace is back on the kept
   tree's config, and the control's server is stopped at the end.

Skipped unless ``ARBOR_GPU_SMOKE_CONFIG`` names a config (the smoke's: a running container of the caller's own, one
free card). The workspace is a directory of its own in that container (``/tmp/at_ws_control``), made and left there;
on a config that serves on ``@host`` (test_gpu_smoke.py), on this machine.

    ARBOR_GPU_SMOKE_CONFIG=smoke.json python3 -m pytest arbor/tests/gpu/test_gpu_control.py -m gpu -v -rs
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from arbor.execute import kept, workspace
from arbor.policy import claude_loop
from arbor.state import CampaignState

CONFIG = os.environ.get("ARBOR_GPU_SMOKE_CONFIG", "")
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not CONFIG, reason="ARBOR_GPU_SMOKE_CONFIG names no config")]
WS = "/tmp/at_ws_control"
#: How long a start may take before the control calls it failed (a 7B model from local disk boots in minutes).
BOOT_S = int(os.environ.get("ARBOR_GPU_SMOKE_BOOT_S", "900"))


def _in(container: str, script: str) -> str:
    """``script`` where the workspace lives: in the container, or here for ``@host`` (a machine with no docker)."""
    r = workspace.run_in(container, ["bash", "-c", script], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"{script}: {r.stderr[-500:]}"
    return r.stdout


def _workspace_config(container: str) -> dict:
    return json.loads(_in(container, f"cat {WS}/arbor/config.json"))


def test_the_control_restores_the_kept_tree_and_its_server_answers(tmp_path):
    config = json.loads(Path(CONFIG).read_text())
    container, cards = config["docker_container"], config["gpu_ids"]
    good = {"server_flags": config.get("server_flags", ""), "server_env": config.get("server_env") or {}}
    config = dict(config, workspace_root=WS, server_boot_s=BOOT_S)
    _in(
        container,
        f"rm -rf {WS} && mkdir -p {WS}/arbor && cd {WS} && git init -q && git config user.email t@t && "
        f"git config user.name t && echo '{json.dumps(good)}' > arbor/config.json && git add -A && "
        "git commit -qm 'the image: the kept tree'",
    )
    session = tmp_path / "session"
    session.mkdir()
    assert kept.ensure(container, config, session), "the kept tree is recorded"
    bad = dict(good, server_flags=f"{good['server_flags']} --a-flag-the-server-refuses 1")
    _in(container, f"cd {WS} && echo '{json.dumps(bad)}' > arbor/config.json && git commit -qam 'iter-1: a bad flag'")
    claude_loop._stop_server(config, container, cards)
    try:
        claude_loop._start_server(config)
        assert not claude_loop._wait_healthy(config, 120), "the candidate's server must not come up"

        at = claude_loop._Pass(CampaignState(), config, container, session, 1)
        result, detail, seconds = claude_loop._control(at, claude_loop._Proposed("a bad flag", "B"), False)
        print(f"\n[gpu control] {result} in {seconds} s: {detail}")
        assert result == "pass", detail
        assert _workspace_config(container) == good, "the control served the kept tree, and left it in place"
        assert claude_loop._one_token(config) == 0, "the control's server is stopped at its end"
        assert (session / "iter_1" / "control" / "server.log").is_file()
    finally:
        claude_loop._stop_server(config, container, cards)
